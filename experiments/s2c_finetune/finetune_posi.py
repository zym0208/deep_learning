"""Fine-tune S2C's position (wrist) predictor, Piano2Posi, on the pianomotion_8020 train split.

In December only the pose U-Nets were fine-tuned, so the wrist error stayed at the released
model's 4.30 cm. Here the wrist predictor is tuned on its own:
  * starts from the copy embedded in piano2pose-{left,right}.ckpt (the one used at test time),
  * HuBERT stays frozen (eval mode, no gradients) -> the audio features given to the pose
    U-Nets do not change, only the wrist guide does; the U-Nets need no retraining,
  * upstream loss (train.py): L1 on valid-frame positions / (1.5, 1.5, 25) + velocity loss,
  * validation is deterministic: wrist XY error (cm) on all valid videos (first 8 s, one clip
    per video), with the singleton mask on (test protocol) and off; step 0 = released model.
Output: <out>/posi_ft.pt (best by validation; load with predict.py --posi_dir <out>),
        <out>/val_log.csv.
"""
import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.utils.data as data

import s2c_common as C


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--s2c_dir', required=True)
    p.add_argument('--pretrained_dir', required=True)
    p.add_argument('--data_root', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--iters', type=int, default=3000)
    p.add_argument('--bs', type=int, default=16)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--wd', type=float, default=0.01)
    p.add_argument('--warmup', type=int, default=100)
    p.add_argument('--sched', choices=['const', 'cosine'], default='cosine')
    p.add_argument('--scope', choices=['head', 'decoder_only'], default='head',
                   help='head = everything except HuBERT; decoder_only = transformer decoder + output map')
    p.add_argument('--train_mask', default='off', choices=['off', 'on'], help='mask during training (upstream: off, batch>1)')
    p.add_argument('--val_every', type=int, default=100)
    p.add_argument('--val_clips', type=int, default=None)
    p.add_argument('--select_mask', default='best', choices=['on', 'off', 'best'],
                   help='which inference mask the best checkpoint is chosen for (best = whichever is lower on valid)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=12)
    return p.parse_args()


def head_params(posi, scope):
    out = []
    for n, prm in posi.named_parameters():
        if n.startswith('audio_encoder_cont.'):
            ok = False
        elif scope == 'decoder_only':
            ok = n.startswith(('transformer_decoder.', 'bs_map_r.'))
        else:
            ok = True
        prm.requires_grad_(ok)
        if ok:
            out.append(prm)
    return out


def head_state(posi):
    return {k: v.detach().cpu().clone() for k, v in posi.state_dict().items() if not k.startswith('audio_encoder_cont.')}


def main():
    a = get_args()
    os.makedirs(a.out, exist_ok=True)
    a.audio_norm = C.AUDIO_NORM
    json.dump(vars(a), open(os.path.join(a.out, 'posi_args.json'), 'w'), indent=1)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    dl, dr, args, ap = C.load_pretrained(a.s2c_dir, a.pretrained_dir)
    PianoPose = C.import_s2c(a.s2c_dir)[0]
    posi = {'left': dl.piano2posi, 'right': dr.piano2posi}
    dl.model.cpu(); dr.model.cpu()           # U-Nets are not needed here
    params = {s: head_params(m, a.scope) for s, m in posi.items()}
    n_tr = sum(x.numel() for s in params for x in params[s])
    print(f'trainable position-predictor parameters (both hands): {n_tr / 1e6:.1f}M', flush=True)
    opt = torch.optim.AdamW([x for s in params for x in params[s]], lr=a.lr, weight_decay=a.wd)
    scale = torch.tensor(C.S2C_SCALE, device=C.DEV)

    # ---- validation data (deterministic)
    vds = PianoPose(args=C.dataset_args(args, a.data_root, False), phase='valid')
    vclips = C.select_clips(vds, a.val_clips, args.train_sec)
    vaudio = C.stack(vclips, 'audio', C.DEV)
    print(f'validation: {len(vclips)} valid videos', flush=True)

    @torch.no_grad()
    def validate():
        res = {}
        for mode in ('on', 'off'):
            for side in ('right', 'left'):
                m = posi[side]
                m.eval()
                hook = C.SingletonMask([m], mode)
                preds = torch.cat([m(vaudio[i:i + 16], args.train_sec * 30) for i in range(0, len(vclips), 16)])
                hook.remove()
                preds = (preds * scale).cpu().numpy()
                rows = []
                for j, c in enumerate(vclips):
                    g = c[side]
                    valid = g[:, 0] > .5
                    if valid.any():
                        d = preds[j][valid, :2] - g[valid, 1:3]
                        rows.append((valid.sum(), np.linalg.norm(d, axis=-1).mean() * 100, preds[j][valid, 1].std() * 1000))
                w = np.array([r[0] for r in rows], float)
                res[f'wrist_{side[0]}_mask{mode}'] = float(np.average([r[1] for r in rows], weights=w))
                res[f'ysd_{side[0]}_mask{mode}'] = float(np.mean([r[2] for r in rows]))
        for m in posi.values():
            m.train()
            m.audio_encoder_cont.eval()
        return res

    # ---- training data
    tds = PianoPose(args=C.dataset_args(args, a.data_root, True), phase='train')
    loader = data.DataLoader(tds, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                             persistent_workers=a.workers > 0)
    log_path = os.path.join(a.out, 'val_log.csv')
    t0 = time.time()
    best = (float('inf'), None, None)

    def log(step, res, train_loss, lr):
        nonlocal best
        rec = {'step': step, 'time_min': round((time.time() - t0) / 60, 2), 'train_loss': train_loss, 'lr': lr, **res}
        modes = ['on', 'off'] if a.select_mask == 'best' else [a.select_mask]
        for mode in modes:
            crit = res[f'wrist_r_mask{mode}']
            if crit < best[0]:
                best = (crit, step, mode)
                torch.save({'left': head_state(posi['left']), 'right': head_state(posi['right']), 'step': step,
                            'mask': mode, 'crit_wrist_r_cm': crit, 'val': res, 'args': vars(a)},
                           os.path.join(a.out, 'posi_ft.pt.tmp'))
                os.replace(os.path.join(a.out, 'posi_ft.pt.tmp'), os.path.join(a.out, 'posi_ft.pt'))
                rec['saved_best'] = mode
        new = not os.path.exists(log_path)
        with open(log_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rec.keys()) + (['saved_best'] if 'saved_best' not in rec else []))
            if new:
                w.writeheader()
            w.writerow(rec)
        print('VAL', json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)

    res0 = validate()
    log(0, res0, None, 0.0)
    if os.path.exists(os.path.join(a.out, 'posi_ft.pt')) and best[1] == 0:
        os.remove(os.path.join(a.out, 'posi_ft.pt'))     # step 0 is the released model, not a fine-tuned one
        best = (best[0], 0, best[2])
    it = iter(loader)
    running = []
    for step in range(1, a.iters + 1):
        if step <= a.warmup:
            lr = a.lr * step / a.warmup
        elif a.sched == 'const':
            lr = a.lr
        else:
            lr = a.lr * 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(1, a.iters - a.warmup)))
        for g in opt.param_groups:
            g['lr'] = lr
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        audio = batch['audio'].to(C.DEV)
        loss = 0
        for side in ('right', 'left'):
            pose = batch[side].to(C.DEV).clone()
            pose[:, :, 1:4] = pose[:, :, 1:4] / scale
            hook = C.SingletonMask([posi[side]], a.train_mask)
            rec_l, vel_l = posi[side](audio, pose.shape[1], gt=pose)
            hook.remove()
            loss = loss + rec_l.mean() + vel_l.mean()       # upstream weight_rec = weight_vel = 1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([x for s in params for x in params[s]], 1.0)
        opt.step()
        running.append(loss.item())
        if step % 50 == 0:
            print(f'step {step} loss {np.mean(running[-50:]):.5f} lr {lr:.2e} {(time.time() - t0) / 60:.1f} min', flush=True)
        if step % a.val_every == 0 or step == a.iters:
            log(step, validate(), float(np.mean(running[-a.val_every:])), lr)
    open(os.path.join(a.out, 'DONE'), 'w').write(json.dumps({'best_wrist_r_cm': best[0], 'step': best[1], 'mask': best[2],
                                                             'step0': res0}) + '\n')
    print('DONE best', best, 'released model:', res0, flush=True)


if __name__ == '__main__':
    main()
