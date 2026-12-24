"""Why can fine-tuning lower the diffusion loss but raise the joint-angle error?  (CPU, about a minute)

For prediction folders of predict.py (right hand, valid frames, finger joints 1-15, all seeds found) per clip:
  err_deg        mean geodesic error per frame (the reported metric, fingers)
  static_deg     error of the clip-mean pose: geodesic(mean pred axis-angle, mean video axis-angle)
  dynamic_deg    error after removing each clip's mean offset (pred - mean_pred + mean_gt vs video)
  amp_ratio      within-clip SD of the axis-angles, prediction / video (motion amplitude)
  speed_ratio    mean angular speed between frames, prediction / video
  seed_spread    mean geodesic distance between two seeds' predictions (sample diversity), if >= 2 seeds
python pose_stats.py --sys released=preds/pre_on december=preds/ftreal_on [best=preds/ft_best] --out pose_stats
"""
import argparse
import glob
import json
import os

import numpy as np

from s2c_common import geodesic_deg


def load(d, clip):
    return np.load(os.path.join(d, clip + '_s2c.npz'))['right_pose'].reshape(-1, 16, 3)[:, 1:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sys', nargs='+', required=True)
    p.add_argument('--out', default='pose_stats')
    a = p.parse_args()
    systems = [x.split('=', 1) for x in a.sys]
    out = {}
    for name, d in systems:
        seeds = sorted(glob.glob(os.path.join(d, 'seed*'))) or [d]
        clips = [c['clip'] for c in json.load(open(os.path.join(seeds[0], 'splits.json')))['test']]
        rows = []
        for c in clips:
            g = np.load(os.path.join(seeds[0], c + '_gt.npz'))
            v = g['valid_right'].ravel() > .5
            if v.sum() < 3:
                continue
            gt = g['right_pose'].reshape(-1, 16, 3)[v, 1:]
            r = {'frames': int(v.sum())}
            acc = []
            preds = []
            for sd in seeds:
                pr = load(sd, c)[v]
                preds.append(pr)
                e = geodesic_deg(pr, gt).mean()
                st = geodesic_deg(pr.mean(0, keepdims=True), gt.mean(0, keepdims=True)).mean()
                dyn = geodesic_deg(pr - pr.mean(0) + gt.mean(0), gt).mean()
                amp = pr.std(0).mean() / max(gt.std(0).mean(), 1e-8)
                sp = np.linalg.norm(np.diff(pr, axis=0), axis=-1).mean() / max(np.linalg.norm(np.diff(gt, axis=0), axis=-1).mean(), 1e-8)
                acc.append([e, st, dyn, amp, sp])
            acc = np.mean(acc, 0)
            r.update(err_deg=acc[0], static_deg=acc[1], dynamic_deg=acc[2], amp_ratio=acc[3], speed_ratio=acc[4])
            if len(preds) > 1:
                r['seed_spread_deg'] = float(np.mean([geodesic_deg(preds[i], preds[j]).mean()
                                                      for i in range(len(preds)) for j in range(i + 1, len(preds))]))
            rows.append(r)
        w = np.array([r['frames'] for r in rows], float)
        keys = [k for k in rows[0] if k != 'frames']
        out[name] = {k: float(np.average([r[k] for r in rows], weights=w)) for k in keys} | {'clips': len(rows), 'seeds': len(seeds)}
        out[name]['per_clip'] = rows
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, 'pose_stats.json'), 'w'), indent=1, default=float)
    keys = ['err_deg', 'static_deg', 'dynamic_deg', 'amp_ratio', 'speed_ratio', 'seed_spread_deg']
    print('| system | ' + ' | '.join(keys) + ' |')
    print('|---|' + '---:|' * len(keys))
    for n, s in out.items():
        print(f'| {n} | ' + ' | '.join(f"{s[k]:.3f}" if k in s else '-' for k in keys) + ' |')


if __name__ == '__main__':
    main()
