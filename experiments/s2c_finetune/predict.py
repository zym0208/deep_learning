"""Batched S2C test/valid predictions with fixed per-clip seeds.

Writes the same files as s2c_tools/cache_predictions.py (so every existing evaluator works):
  <out>/<clip>_s2c.npz   right_pose, left_pose (radians), right_trans, left_trans (m), fps
  <out>/<clip>_gt.npz    ground truth + valid_right / valid_left
  <out>/splits.json      {'test': [...clips in order...]}  (key = --mode)
  <out>/summary.json     right-hand metrics (frame-weighted) + run settings

Examples
  # released model, upstream inference protocol (mask on), three sampling seeds
  python predict.py --s2c_dir $S2C --pretrained_dir $S2C/checkpoints/s2c/piano2pose \
      --data_root $D --mode test --seeds 0 1 2 --mask on --out preds/pre_maskon
  # a fine-tuned U-Net checkpoint, a fine-tuned wrist predictor
  python predict.py ... --unet_ckpt runs/ft_bs16/best.pt --posi_dir runs/posi_ft --out preds/x
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import s2c_common as C


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--s2c_dir', required=True)
    p.add_argument('--pretrained_dir', required=True, help='folder with piano2pose-{left,right}.ckpt, args.txt, args_posi.txt')
    p.add_argument('--unet_ckpt', default=None, help='finetune.py checkpoint (best.pt / last.pt)')
    p.add_argument('--use_ema', type=int, default=1, help='use EMA weights from --unet_ckpt when present')
    p.add_argument('--posi_dir', default=None, help='fine-tuned position predictor (finetune_posi.py output)')
    p.add_argument('--data_root', required=True)
    p.add_argument('--mode', default='test', choices=['test', 'valid', 'train'])
    p.add_argument('--n_clips', type=int, default=None)
    p.add_argument('--clips_json', default=None, help='splits.json whose clip list must be reproduced (e.g. cache_8020)')
    p.add_argument('--seeds', type=int, nargs='+', default=[0])
    p.add_argument('--mask', default='on', choices=['on', 'off', 'upstream'], help='singleton mask in the U-Net condition encoders')
    p.add_argument('--posi_mask', default=None, choices=['on', 'off', 'upstream'], help='mask in the position predictors (default: = --mask)')
    p.add_argument('--bs', type=int, default=64)
    p.add_argument('--out', required=True)
    p.add_argument('--check_trans_against', default=None,
                   help='cache dir with <clip>_s2c.npz made by cache_predictions.py; reports max wrist difference (guides are deterministic)')
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dl, dr, args, _ = C.load_pretrained(a.s2c_dir, a.pretrained_dir, posi_dir=a.posi_dir)
    tag = 'pretrained'
    if a.unet_ckpt:
        ck = torch.load(a.unet_ckpt, map_location='cpu')
        key = 'ema' if a.use_ema and ck.get('ema') else None
        src = ck['ema'] if key else ck
        for side, d in (('left', dl), ('right', dr)):
            own = d.model.state_dict()
            for k, v in src[side].items():
                own[k].copy_(v)
        tag = f"{a.unet_ckpt} step {ck.get('step')} ({'ema' if key else ck.get('weights', 'raw')})"
    dl.eval(); dr.eval()
    a.posi_mask = a.posi_mask or a.mask
    mask = C.SingletonMask([dl.model, dr.model], a.mask)
    pmask = C.SingletonMask([dl.piano2posi, dr.piano2posi], a.posi_mask)

    PianoPose = C.import_s2c(a.s2c_dir)[0]
    ds = PianoPose(args=C.dataset_args(args, a.data_root, False), phase=a.mode)
    t0 = time.time()
    clips = C.select_clips(ds, a.n_clips, args.train_sec, verbose=True)
    if a.clips_json:
        want = [c['clip'] for c in json.load(open(a.clips_json))[a.mode if a.mode != 'valid' else 'val']]
        have = {c['clip']: c for c in clips}
        missing = [w for w in want if w not in have]
        assert not missing, f'{len(missing)} clips of {a.clips_json} not selected, e.g. {missing[:3]}'
        clips = [have[w] for w in want]
    print(f'{len(clips)} clips selected in {time.time() - t0:.0f}s; model: {tag}; mask {a.mask}; audio norm {C.AUDIO_NORM}', flush=True)

    half = args.bs_dim // 2
    scale = torch.tensor(C.S2C_SCALE, device=C.DEV)
    multi = len(a.seeds) > 1
    summaries = {}
    for seed in a.seeds:
        out = os.path.join(a.out, f'seed{seed}') if multi else a.out
        os.makedirs(out, exist_ok=True)
        rows = []
        for i in range(0, len(clips), a.bs):
            part = clips[i:i + a.bs]
            audio = C.stack(part, 'audio', C.DEV)
            g_l, c_l, g_r, c_r = C.guides_and_conds(dl, dr, audio, args.train_sec * 30)
            seeds = [C.clip_seed(seed, c['clip']) for c in part]
            t1 = time.time()
            p_l, p_r = C.sample_pair(dl, dr, g_l, c_l, g_r, c_r, seeds)
            pose = torch.cat([p_r, p_l], 1).permute(0, 2, 1).float().cpu().numpy() * np.pi    # B, N, 96
            guide = (torch.cat([g_r, g_l], 2) * scale.repeat(2)).float().cpu().numpy()        # B, N, 6
            for j, c in enumerate(part):
                pr, pl = pose[j, :, :half], pose[j, :, half:]
                tr, tl = guide[j, :, :3], guide[j, :, 3:]
                np.savez(f"{out}/{c['clip']}_s2c.npz", right_pose=pr, left_pose=pl, right_trans=tr, left_trans=tl, fps=30)
                rp, lp = c['right'], c['left']
                np.savez(f"{out}/{c['clip']}_gt.npz", right_pose=rp[:, 4:], left_pose=lp[:, 4:],
                         right_trans=rp[:, 1:4], left_trans=lp[:, 1:4],
                         valid_right=rp[:, 0], valid_left=lp[:, 0], fps=30)
                r = C.clip_metrics(pr, rp[:, 4:], tr, rp[:, 1:4], rp[:, 0] > 0.5)
                if r:
                    r['clip'] = c['clip']
                rows.append(r)
            print(f'seed {seed}: {i + len(part)}/{len(clips)} clips, batch sampled in {time.time() - t1:.0f}s', flush=True)
        key = 'val' if a.mode == 'valid' else a.mode
        json.dump({key: [dict(clip=c['clip'], up=c['up'], video=c['video'], frames=[0, args.train_sec * 30]) for c in clips],
                   'note': f'predict.py, model {tag}, audio norm {C.AUDIO_NORM}, mask {a.mask}, posi mask {a.posi_mask}, posi {a.posi_dir}, seed {seed}'},
                  open(f'{out}/splits.json', 'w'), indent=1)
        s = C.weighted_summary(rows)
        summaries[seed] = s
        json.dump(dict(summary=s, model=tag, audio_norm=C.AUDIO_NORM, mask=a.mask, posi_mask=a.posi_mask, seed=seed, posi_dir=a.posi_dir, per_clip=rows),
                  open(f'{out}/summary.json', 'w'), indent=1)
        print('SUMMARY seed', seed, json.dumps(s), flush=True)

    if a.check_trans_against:
        out = os.path.join(a.out, f'seed{a.seeds[0]}') if multi else a.out
        diffs = []
        for c in clips:
            f = os.path.join(a.check_trans_against, c['clip'] + '_s2c.npz')
            if os.path.exists(f):
                old, new = np.load(f), np.load(os.path.join(out, c['clip'] + '_s2c.npz'))
                diffs.append(np.abs(old['right_trans'] - new['right_trans']).max())
        print(f'CHECK wrist vs {a.check_trans_against}: {len(diffs)} clips, max |diff| = {1000 * max(diffs):.4f} mm, '
              f'median {1000 * np.median(diffs):.4f} mm', flush=True)
    if multi:
        keys = list(summaries[a.seeds[0]].keys())
        agg = {k: [summaries[s][k] for s in a.seeds] for k in keys}
        json.dump(dict(per_seed=summaries, mean={k: float(np.mean(v)) for k, v in agg.items()},
                       sd={k: float(np.std(v, ddof=1)) for k, v in agg.items()}), open(f'{a.out}/summary_seeds.json', 'w'), indent=1)
        print('SEEDS', {k: (round(float(np.mean(v)), 4), round(float(np.std(v, ddof=1)), 4)) for k, v in agg.items()})
    mask.remove(); pmask.remove()


if __name__ == '__main__':
    main()
