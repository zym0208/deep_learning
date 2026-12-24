"""Per-axis wrist analysis (right hand, valid frames) for prediction folders of predict.py.

For every clip: signed mean error per axis (pred - video, mm), absolute mean error per axis, within-clip SD of
prediction and video per axis (motion amplitude), and depth drift (slope of the z error over the clip, mm/s).
The wrist guide does not depend on the sampling seed, so seed0 is used.
python wrist_axes.py --gt_dir preds/pre_on/seed0 --sys released=preds/pre_posioff/seed0 tuned=preds/pre_posift/seed0 --out wrist_axes
"""
import argparse
import csv
import json
import os

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gt_dir', required=True)
    p.add_argument('--sys', nargs='+', required=True)
    p.add_argument('--out', default='wrist_axes')
    a = p.parse_args()
    systems = [x.split('=', 1) for x in a.sys]
    clips = [c['clip'] for c in json.load(open(os.path.join(a.gt_dir, 'splits.json')))['test']]
    rows, agg = [], {n: [] for n, _ in systems}
    for c in clips:
        g = np.load(os.path.join(a.gt_dir, c + '_gt.npz'))
        v = g['valid_right'].ravel() > .5
        if v.sum() < 2:
            continue
        gt = g['right_trans'][v] * 1000
        t = np.arange(len(v))[v] / 30.0
        for n, d in systems:
            pr = np.load(os.path.join(d, c + '_s2c.npz'))['right_trans'][v] * 1000
            e = pr - gt
            r = dict(clip=c, system=n, frames=int(v.sum()))
            for i, ax in enumerate('xyz'):
                r[f'bias_{ax}'] = float(e[:, i].mean())
                r[f'abs_{ax}'] = float(np.abs(e[:, i]).mean())
                r[f'sd_pred_{ax}'] = float(pr[:, i].std())
                r[f'sd_gt_{ax}'] = float(gt[:, i].std())
            r['z_drift_mm_per_s'] = float(np.polyfit(t, e[:, 2], 1)[0])
            rows.append(r)
            agg[n].append(r)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'per_clip.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summ = {}
    keys = [k for k in rows[0] if k not in ('clip', 'system', 'frames')]
    for n, rs in agg.items():
        wts = np.array([r['frames'] for r in rs], float)
        summ[n] = {k: float(np.average([r[k] for r in rs], weights=wts)) for k in keys}
        summ[n]['median_abs_z'] = float(np.median([r['abs_z'] for r in rs]))
        summ[n]['clips'] = len(rs)
    json.dump(summ, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
    print('| system | ' + ' | '.join(keys) + ' | median abs z |')
    for n, s in summ.items():
        print(f'| {n} | ' + ' | '.join(f'{s[k]:.1f}' for k in keys) + f" | {s['median_abs_z']:.1f} |")


if __name__ == '__main__':
    main()
