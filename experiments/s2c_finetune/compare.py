"""Paired comparison of prediction folders written by predict.py (summary.json per seed).

For every system: frame-weighted right-hand errors per seed, mean and SD over seeds.
For every system vs the reference: per-clip differences averaged over the seeds both have,
5,000 paired bootstrap resamples of clips -> 95% interval, and the share of clips that improve.

python compare.py --ref pre_on=preds/pre_maskon --sys pre_off=preds/pre_maskoff ft_dec=preds/ft_dec \
    --out compare_test.md
"""
import argparse
import glob
import json
import os

import numpy as np

KEYS = ('rot_all_deg', 'rot_fingers_deg', 'wrist_xy_cm', 'wrist_3d_cm')


def load(d):
    files = sorted(glob.glob(os.path.join(d, 'seed*', 'summary.json'))) or [os.path.join(d, 'summary.json')]
    runs = {}
    for f in files:
        s = json.load(open(f))
        runs[s.get('seed', 0)] = {r['clip']: r for r in s['per_clip'] if r}
    return runs


def per_clip_mean(runs, seeds, clips):
    return {k: np.array([np.mean([runs[s][c][k] for s in seeds]) for c in clips]) for k in KEYS}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ref', required=True, help='name=folder')
    p.add_argument('--sys', nargs='+', default=[], help='name=folder ...')
    p.add_argument('--out', default='compare.md')
    p.add_argument('--boot', type=int, default=5000)
    a = p.parse_args()
    systems = [x.split('=', 1) for x in [a.ref] + a.sys]
    data = {n: load(d) for n, d in systems}
    ref = systems[0][0]
    rng = np.random.default_rng(42)
    lines = ['| System | seeds | clips | rotation deg | finger deg | wrist XY cm | wrist 3-D cm |', '|---|---:|---:|---:|---:|---:|---:|']
    table = {}
    for n, _ in systems:
        runs = data[n]
        clips = sorted(set.intersection(*[set(r) for r in runs.values()]))
        per_seed = []
        for s, r in runs.items():
            w = np.array([r[c]['frames'] for c in clips], float)
            per_seed.append([np.average([r[c][k] for c in clips], weights=w) for k in KEYS])
        per_seed = np.array(per_seed)
        sd = per_seed.std(0, ddof=1) if len(per_seed) > 1 else np.zeros(len(KEYS))
        table[n] = dict(seeds=sorted(runs), clips=len(clips), mean=per_seed.mean(0).tolist(), sd_over_seeds=sd.tolist(),
                        per_seed=per_seed.tolist())
        cells = [f'{m:.3f} ± {s:.3f}' if len(per_seed) > 1 else f'{m:.3f}' for m, s in zip(per_seed.mean(0), sd)]
        lines.append(f'| {n} | {len(runs)} | {len(clips)} | ' + ' | '.join(cells) + ' |')
    lines += ['', f'Paired differences vs {ref} (system minus reference; negative = better), clips resampled {a.boot}x:', '',
              '| System | seeds used | rotation deg [95% CI] | finger deg [95% CI] | wrist XY cm [95% CI] | wrist 3-D cm [95% CI] | clips improved (rotation) |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for n, _ in systems[1:]:
        seeds = sorted(set(data[n]) & set(data[ref])) or None
        if seeds is None:          # different seeds: average each system over its own seeds
            sa, sb = sorted(data[n]), sorted(data[ref])
        else:
            sa = sb = seeds
        clips = sorted(set.intersection(*[set(data[n][s]) for s in sa], *[set(data[ref][s]) for s in sb]))
        A, B = per_clip_mean(data[n], sa, clips), per_clip_mean(data[ref], sb, clips)
        w = np.array([data[ref][sb[0]][c]['frames'] for c in clips], float)
        idx = rng.integers(len(clips), size=(a.boot, len(clips)))
        cells, res = [], {}
        for k in KEYS:
            d = A[k] - B[k]
            est = np.average(d, weights=w)
            bs = (d[idx] * w[idx]).sum(1) / w[idx].sum(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            res[k] = dict(diff=float(est), lo=float(lo), hi=float(hi))
            cells.append(f'{est:+.3f} [{lo:+.3f}, {hi:+.3f}]')
        better = float(np.mean(A['rot_all_deg'] < B['rot_all_deg']))
        res['clips_improved_rot'] = better
        table[n]['vs_ref'] = res
        lines.append(f"| {n} | {'same ' + str(len(sa)) if seeds else f'{len(sa)}/{len(sb)}'} | " + ' | '.join(cells) + f' | {100 * better:.0f}% |')
    md = '\n'.join(lines)
    open(a.out, 'w').write(md + '\n')
    json.dump(table, open(os.path.splitext(a.out)[0] + '.json', 'w'), indent=1)
    print(md)


if __name__ == '__main__':
    main()
