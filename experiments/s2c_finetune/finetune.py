"""Fine-tune the released S2C dual-hand diffusion U-Nets on the pianomotion_8020 train split,
with a validation protocol that can actually tell whether fine-tuning helps.

What differs from the December run (Parnia's train_diffusion.py --pretrained_dir, "ft_real"):
  * step 0 (the released model) is validated, so "no improvement" is detectable;
  * validation uses ALL valid videos (one clip each, first 8 s = the test protocol), not
    4 random batches of 2 random windows from the first 50 clips;
  * two validation signals:
      - denoise: diffusion loss at fixed (t, noise) pairs per clip (deterministic, cheap),
      - sample : full 1000-step sampling with fixed per-clip seeds, right-hand joint-angle
                 error in degrees (the test metric), mask setting as at test time;
    optional legacy: the December validation (random windows/noise, upstream loss), repeated,
    to measure how noisy the December checkpoint choice was;
  * options against over-fitting a 2 x 384M-parameter model on ~700 videos:
    larger batch (+ gradient accumulation), warm-up + cosine LR, EMA weights,
    decoupled pull toward the pretrained weights (L2-SP), and training only a subset;
  * the position predictor can be kept in eval mode while computing the conditions
    (upstream keeps it in train mode: dropout + HuBERT layer-drop in the conditions).
Checkpoints store only the tuned tensors (raw and EMA): best.pt (by --select) and last.pt.
Every evaluation is appended to <run>/val_log.csv (for curves in the report).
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

SCOPES = {
    'all': lambda n: True,
    'decoder': lambda n: n.startswith(('ups.', 'final_', 'mid_', 'diff_attn.')),
    'cond': lambda n: n.startswith(('transformer_encoder.', 'transformer_decoder.', 'cond_feature_map.', 'init_conv.')),
    'out': lambda n: n.startswith(('final_res_block.', 'final_conv.', 'ups.3.')),
    'bitfit': lambda n: n.endswith('bias') or n.endswith('.g') or 'norm' in n,
}


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--s2c_dir', required=True)
    p.add_argument('--pretrained_dir', required=True)
    p.add_argument('--data_root', required=True)
    p.add_argument('--out', required=True)
    # optimisation
    p.add_argument('--iters', type=int, default=3000)
    p.add_argument('--bs', type=int, default=16)
    p.add_argument('--accum', type=int, default=1)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--sched', choices=['const', 'cosine'], default='cosine')
    p.add_argument('--warmup', type=int, default=100)
    p.add_argument('--clip_grad', type=float, default=1.0, help='0 = off (December run: off)')
    p.add_argument('--ema', type=float, default=0.999, help='0 = off')
    p.add_argument('--sp_decay', type=float, default=0.0,
                   help='decoupled L2-SP: after each step w -= lr_t * sp_decay * (w - w_pretrained)')
    p.add_argument('--scope', choices=list(SCOPES), default='all')
    p.add_argument('--vel_w', type=float, default=0.0)
    p.add_argument('--acc_w', type=float, default=0.0)
    p.add_argument('--posi_eval', type=int, default=0, help='1 = position predictor in eval mode when computing conditions')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=12)
    # validation
    p.add_argument('--val_every', type=int, default=250)
    p.add_argument('--sample_every', type=int, default=500, help='full sampling validation (multiple of val_every)')
    p.add_argument('--val_clips', type=int, default=None, help='limit valid videos (default all)')
    p.add_argument('--val_mask', default='on', choices=['on', 'off'], help='mask setting used for sampling validation (test protocol: on)')
    p.add_argument('--denoise_k', type=int, default=8, help='fixed timesteps per clip for the denoise loss')
    p.add_argument('--sample_bs', type=int, default=64)
    p.add_argument('--legacy_val_batches', type=int, default=0, help='December validation: N batches of 2 (0 = off)')
    p.add_argument('--legacy_val_repeats', type=int, default=2)
    p.add_argument('--select', choices=['sample', 'denoise'], default='sample')
    p.add_argument('--time_limit_min', type=float, default=0, help='save resume.pt and exit after this many minutes')
    return p.parse_args()


class Trainable:
    """Raw weights, pretrained copy (for L2-SP) and EMA for the tuned U-Net tensors of both hands."""

    def __init__(self, diffs, scope, ema, sp):
        self.names = {}
        self.params, self.ema, self.ref = {}, {}, {}
        for side, d in diffs.items():
            sel = SCOPES[scope]
            names = [n for n, _ in d.model.named_parameters() if sel(n)]
            for n, prm in d.model.named_parameters():
                prm.requires_grad_(n in names)
            self.names[side] = names
            P = dict(d.model.named_parameters())
            self.params[side] = [P[n] for n in names]
            if ema:
                self.ema[side] = [x.detach().clone() for x in self.params[side]]
            if sp:
                self.ref[side] = [x.detach().clone() for x in self.params[side]]
        self.ema_decay = ema

    def all_params(self):
        return [x for s in self.params for x in self.params[s]]

    def count(self):
        return sum(x.numel() for x in self.all_params())

    @torch.no_grad()
    def after_step(self, lr, sp):
        for s in self.params:
            if sp:
                diff = torch._foreach_sub(self.params[s], self.ref[s])
                torch._foreach_add_(self.params[s], diff, alpha=-lr * sp)
            if self.ema_decay:
                torch._foreach_lerp_(self.ema[s], self.params[s], 1 - self.ema_decay)

    def state(self, which):
        src = self.params if which == 'raw' else self.ema
        return {s: {n: x.detach().cpu().clone() for n, x in zip(self.names[s], src[s])} for s in src}

    @torch.no_grad()
    def swap_ema(self):
        """swap raw <-> EMA in place (call twice to restore)"""
        for s in self.params:
            for x, e in zip(self.params[s], self.ema[s]):
                tmp = x.detach().clone()
                x.copy_(e)
                e.copy_(tmp)


def lr_at(step, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    if a.sched == 'const':
        return a.lr
    prog = (step - a.warmup) / max(1, a.iters - a.warmup)
    return a.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


def train_loss(dl, dr, batch, a):
    """One upstream training step (train_diffusion.py), both hands."""
    audio, right_pose, left_pose = batch['audio'], batch['right'], batch['left']
    gt_left = left_pose[:, :, 4:].permute(0, 2, 1) / np.pi
    gt_right = right_pose[:, :, 4:].permute(0, 2, 1) / np.pi
    guide_left, cond_left = dl.getGuideAndCond(gt_left, audio=audio)
    guide_right, cond_right = dr.getGuideAndCond(gt_right, audio=audio)
    g_l = torch.cat([guide_left, guide_right], 2)
    g_r = torch.cat([guide_right, guide_left], 2)
    b = gt_left.shape[0]
    t = torch.randint(0, dl.num_timesteps, (b,), device=gt_left.device).long()
    (xl, rl, tl, hl), nl, xtl = dl.forward_down(gt_left, t, g_l, cond_left)
    (xr, rr, tr, hr), nr, xtr = dr.forward_down(gt_right, t, g_r, cond_right)
    loss_l = dl(xl, xr, rl, t, tl, hl, nl, gt_left, xtl)
    loss_r = dr(xr, xl, rr, t, tr, hr, nr, gt_right, xtr)
    return loss_l, loss_r


class Validator:
    def __init__(self, dl, dr, args, a, PianoPose):
        ds = PianoPose(args=C.dataset_args(args, a.data_root, False), phase='valid')
        self.clips = C.select_clips(ds, a.val_clips, args.train_sec)
        self.a = a
        dev = C.DEV
        audio = C.stack(self.clips, 'audio', dev)
        mask = C.SingletonMask(C.mask_modules(dl, dr), a.val_mask)
        g_l, c_l, g_r, c_r = C.guides_and_conds(dl, dr, audio, args.train_sec * 30)
        mask.remove()
        self.g_l, self.c_l, self.g_r, self.c_r = g_l, c_l, g_r, c_r     # mask-on conds for sampling
        # conditions as seen in training (batch > 1 -> no mask) for the denoise loss
        mask = C.SingletonMask(C.mask_modules(dl, dr), 'off')
        self.tg_l, self.tc_l, self.tg_r, self.tc_r = C.guides_and_conds(dl, dr, audio, args.train_sec * 30)
        mask.remove()
        right = C.stack(self.clips, 'right', dev)
        left = C.stack(self.clips, 'left', dev)
        self.gt_r = right[:, :, 4:].permute(0, 2, 1) / np.pi
        self.gt_l = left[:, :, 4:].permute(0, 2, 1) / np.pi
        self.right_np = [c['right'] for c in self.clips]
        n = len(self.clips)
        g = torch.Generator(device=dev).manual_seed(1234)
        K = a.denoise_k
        self.ts = [torch.full((n,), int((k + 0.5) * dl.num_timesteps / K), device=dev, dtype=torch.long) for k in range(K)]
        self.noise = [(torch.randn(self.gt_l.shape, generator=g, device=dev),
                       torch.randn(self.gt_r.shape, generator=g, device=dev)) for _ in range(K)]
        self.scale = torch.tensor(C.S2C_SCALE, device=dev)
        print(f'validation: {n} valid videos (one clip each, first {args.train_sec} s)', flush=True)
        if a.legacy_val_batches:
            lds = PianoPose(args=C.dataset_args(args, a.data_root, True), phase='valid', tiny=True)
            self.legacy_loader = data.DataLoader(lds, batch_size=2, drop_last=False)

    @torch.no_grad()
    def denoise(self, dl, dr):
        tot, bs = [], 32
        for t, (nl, nr) in zip(self.ts, self.noise):
            for i in range(0, len(self.clips), bs):
                sl = slice(i, i + bs)
                g_l = torch.cat([self.tg_l[sl], self.tg_r[sl]], 2)
                g_r = torch.cat([self.tg_r[sl], self.tg_l[sl]], 2)
                (xl, rl, tl, hl), _, xtl = dl.forward_down(self.gt_l[sl], t[sl], g_l, self.tc_l[sl], noise=nl[sl])
                (xr, rr, tr, hr), _, xtr = dr.forward_down(self.gt_r[sl], t[sl], g_r, self.tc_r[sl], noise=nr[sl])
                ll = dl(xl, xr, rl, t[sl], tl, hl, nl[sl], self.gt_l[sl], xtl)
                lr = dr(xr, xl, rr, t[sl], tr, hr, nr[sl], self.gt_r[sl], xtr)
                tot.append(((ll + lr) / 2).item() * (min(i + bs, len(self.clips)) - i))
        return float(np.sum(tot) / (len(self.clips) * len(self.ts)))

    @torch.no_grad()
    def sample(self, dl, dr):
        mask = C.SingletonMask(C.mask_modules(dl, dr), self.a.val_mask)
        rows, rows_l = [], []
        bs = self.a.sample_bs
        for i in range(0, len(self.clips), bs):
            sl = slice(i, i + bs)
            seeds = [C.clip_seed(0, c['clip']) for c in self.clips[sl]]
            p_l, p_r = C.sample_pair(dl, dr, self.g_l[sl], self.c_l[sl], self.g_r[sl], self.c_r[sl], seeds)
            pr = p_r.permute(0, 2, 1).cpu().numpy() * np.pi
            pl = p_l.permute(0, 2, 1).cpu().numpy() * np.pi
            tr = (self.g_r[sl] * self.scale).cpu().numpy()
            tl = (self.g_l[sl] * self.scale).cpu().numpy()
            for j, c in enumerate(self.clips[sl]):
                rows.append(C.clip_metrics(pr[j], c['right'][:, 4:], tr[j], c['right'][:, 1:4], c['right'][:, 0] > .5))
                rows_l.append(C.clip_metrics(pl[j], c['left'][:, 4:], tl[j], c['left'][:, 1:4], c['left'][:, 0] > .5))
        mask.remove()
        s = C.weighted_summary(rows)
        sl_ = C.weighted_summary(rows_l)
        return {'rot_r': s['rot_all_deg'], 'fing_r': s['rot_fingers_deg'], 'wrist_r': s['wrist_xy_cm'],
                'rot_l': sl_['rot_all_deg'], 'per_clip_rot_r': [r['rot_all_deg'] if r else None for r in rows]}

    @torch.no_grad()
    def legacy(self, dl, dr):
        """December validation: upstream train_diffusion.py loop on --legacy_val_batches batches
        of 2 random windows from the first 50 shuffled valid clips, upstream sampler and RNG."""
        from models.utils import velocity_loss
        out = []
        for _ in range(self.a.legacy_val_repeats):
            losses = []
            for v_idx, batch in enumerate(self.legacy_loader):
                if v_idx >= self.a.legacy_val_batches:
                    break
                batch = {k: v.to(C.DEV) for k, v in batch.items()}
                audio, right_pose, left_pose = batch['audio'], batch['right'], batch['left']
                gt = torch.cat([right_pose[:, :, 4:], left_pose[:, :, 4:]], 2) / np.pi
                gt_left = left_pose[:, :, 4:].permute(0, 2, 1) / np.pi
                gt_right = right_pose[:, :, 4:].permute(0, 2, 1) / np.pi
                guide_left, cond_left = dl.getGuideAndCond(gt_left, audio=audio)
                guide_right, cond_right = dr.getGuideAndCond(gt_right, audio=audio)
                ph_l, ph_r = dl.sample(torch.cat([guide_left, guide_right], 2), cond_left,
                                       torch.cat([guide_right, guide_left], 2), cond_right, dr.model, gt_left.shape[0])
                pose_hat = torch.cat([ph_r, ph_l], 1).permute(0, 2, 1)
                half = pose_hat.shape[2] // 2
                right_hat, left_hat = pose_hat[:, :, :half], pose_hat[:, :, half:]
                sel_hat = torch.cat([right_hat[right_pose[:, :, 0] == 1], left_hat[left_pose[:, :, 0] == 1]], 0)
                sel_gt = torch.cat([right_pose[right_pose[:, :, 0] == 1], left_pose[left_pose[:, :, 0] == 1]], 0)[:, 4:] / np.pi
                f = torch.nn.functional.l1_loss
                losses.append((f(sel_gt, sel_hat) + velocity_loss(gt, pose_hat, f)).item())
            out.append(float(np.mean(losses)))
        return out


def main():
    a = get_args()
    os.makedirs(a.out, exist_ok=True)
    a.audio_norm = C.AUDIO_NORM
    json.dump(vars(a), open(os.path.join(a.out, 'ft_args.json'), 'w'), indent=1)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dl, dr, args, _ = C.load_pretrained(a.s2c_dir, a.pretrained_dir)
    PianoPose = C.import_s2c(a.s2c_dir)[0]
    for d in (dl, dr):
        d.train_velLoss_weight, d.train_acceLoss_weight = a.vel_w, a.acc_w
    tr = Trainable({'left': dl, 'right': dr}, a.scope, a.ema, a.sp_decay)
    print(f'scope {a.scope}: {tr.count() / 1e6:.1f}M trainable parameters (both hands)', flush=True)
    opt = torch.optim.Adam(tr.all_params(), lr=a.lr)

    val = Validator(dl, dr, args, a, PianoPose)
    train_ds = PianoPose(args=C.dataset_args(args, a.data_root, True), phase='train')
    loader = data.DataLoader(train_ds, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                             persistent_workers=a.workers > 0, worker_init_fn=lambda w: random.seed(a.seed * 100 + w + int(time.time())))

    log_path = os.path.join(a.out, 'val_log.csv')
    resume_path = os.path.join(a.out, 'resume.pt')
    start, best = 0, (float('inf'), None)
    if os.path.exists(resume_path):
        rs = torch.load(resume_path, map_location='cpu')
        for s, d in (('left', dl), ('right', dr)):
            own = d.model.state_dict()
            for k, v in rs['raw'][s].items():
                own[k].copy_(v)
        if a.ema:
            for s in tr.ema:
                for x, n in zip(tr.ema[s], tr.names[s]):
                    x.copy_(rs['ema'][s][n])
        opt.load_state_dict(rs['opt'])
        start, best = rs['step'] + 1, tuple(rs['best'])
        print('resumed at step', start, 'best', best, flush=True)
        del rs

    def evaluate(step):
        best = nonlocal_state['best']
        dl.eval(); dr.eval()
        rec = {'step': step, 'time_min': round((time.time() - t_start) / 60, 2)}
        rec['denoise_raw'] = val.denoise(dl, dr)
        use_ema = a.ema and step > 0
        if use_ema:
            tr.swap_ema()
            rec['denoise_ema'] = val.denoise(dl, dr)
        do_sample = step % a.sample_every == 0 or step == a.iters
        if do_sample:
            s = val.sample(dl, dr)
            per_clip = s.pop('per_clip_rot_r')
            rec.update(s)
            json.dump(per_clip, open(os.path.join(a.out, f'val_clips_step{step}.json'), 'w'))
        if a.legacy_val_batches and do_sample:
            if use_ema:
                tr.swap_ema()       # legacy val used raw weights in December
            for k, v in enumerate(val.legacy(dl, dr)):
                rec[f'legacy_{k}'] = v
            if use_ema:
                tr.swap_ema()
        crit = rec.get('rot_r') if a.select == 'sample' else rec.get('denoise_ema', rec['denoise_raw'])
        if crit is not None and step > 0 and crit < best[0]:
            best = (crit, step)
            # params hold exactly the evaluated weights here (EMA swapped in when enabled)
            weights = {sd: {n: x.detach().cpu().clone() for n, x in zip(tr.names[sd], tr.params[sd])} for sd in tr.params}
            tmp = os.path.join(a.out, 'best.pt.tmp')
            torch.save({'step': step, 'crit': crit, 'select': a.select, 'scope': a.scope, 'args': vars(a),
                        'weights': 'ema' if use_ema else 'raw', 'ema': None, **weights}, tmp)
            os.replace(tmp, os.path.join(a.out, 'best.pt'))
            rec['saved_best'] = 1
        if use_ema:
            tr.swap_ema()
        nonlocal_state['best'] = best
        dl.train(); dr.train()
        if a.posi_eval:
            dl.piano2posi.eval(); dr.piano2posi.eval()
        new = not os.path.exists(log_path)
        keys = ['step', 'time_min', 'denoise_raw', 'denoise_ema', 'rot_r', 'fing_r', 'wrist_r', 'rot_l'] + \
               [f'legacy_{k}' for k in range(a.legacy_val_repeats)] + ['train_loss', 'lr', 'saved_best']
        rec['train_loss'] = nonlocal_state.get('train_loss')
        rec['lr'] = nonlocal_state.get('lr')
        with open(log_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            if new:
                w.writeheader()
            w.writerow(rec)
        print('VAL', json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)

    nonlocal_state = {'best': best}
    t_start = time.time()
    if start == 0:
        evaluate(0)
        best = nonlocal_state['best']
    dl.train(); dr.train()
    if a.posi_eval:
        dl.piano2posi.eval(); dr.piano2posi.eval()
    it = iter(loader)
    running = []
    for step in range(start + 1, a.iters + 1):
        if a.time_limit_min and (time.time() - t_start) > a.time_limit_min * 60:
            torch.save({'raw': tr.state('raw'), 'ema': tr.state('ema') if a.ema else None, 'opt': opt.state_dict(),
                        'step': step - 1, 'best': list(nonlocal_state['best'])}, resume_path + '.tmp')
            os.replace(resume_path + '.tmp', resume_path)
            print('time limit: saved resume.pt at step', step - 1, flush=True)
            return
        lr = lr_at(step - 1, a)
        for g in opt.param_groups:
            g['lr'] = lr
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(a.accum):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            batch = {k: v.to(C.DEV, non_blocking=True) for k, v in batch.items()}
            ll, lr_ = train_loss(dl, dr, batch, a)
            loss = (ll + lr_) / a.accum
            loss.backward()
            tot += loss.item()
        if a.clip_grad:
            torch.nn.utils.clip_grad_norm_(tr.all_params(), a.clip_grad)
        opt.step()
        tr.after_step(lr, a.sp_decay)
        running.append(tot)
        if step % 50 == 0:
            print(f'step {step} loss {np.mean(running[-50:]):.5f} lr {lr:.2e} {(time.time() - t_start) / 60:.1f} min', flush=True)
        if step % a.val_every == 0 or step == a.iters:
            nonlocal_state['train_loss'] = float(np.mean(running[-a.val_every:]))
            nonlocal_state['lr'] = lr
            evaluate(step)
    # last.pt keeps the weights that validation scored (EMA when enabled) to save disk
    torch.save({'step': a.iters, 'scope': a.scope, 'args': vars(a), 'weights': 'ema' if a.ema else 'raw',
                **tr.state('ema' if a.ema else 'raw'), 'ema': None}, os.path.join(a.out, 'last.pt'))
    if os.path.exists(resume_path):
        os.remove(resume_path)
    open(os.path.join(a.out, 'DONE'), 'w').write(json.dumps({'best': nonlocal_state['best']}) + '\n')
    print('DONE best', nonlocal_state['best'], flush=True)


if __name__ == '__main__':
    main()
