"""Build the report's results table from results_8020.csv and keypress_<name>.json.
Run in $VSC_DATA/S2C:  python3 make_table.py > results_table.md
"""
import csv, glob, json, os
import numpy as np

ORDER = ['S2C_pretrained', 'S2C_finetuned', 'Model2']
NICE = {'S2C_pretrained': 'S2C pretrained', 'S2C_finetuned': 'S2C fine-tuned',
        'Model2': 'Model 2 (from scratch)'}

rows = {}
for path in sorted(glob.glob('results_8020*.csv')):
    for r in csv.DictReader(open(path)):
        rows[r['name']] = r          # last run per model wins


def key(name):
    f = f'keypress_{name}.json'
    if not os.path.exists(f):
        return None
    k = [r for r in json.load(open(f)) if r['fit_rms_keys'] < 1.0]
    if not k:
        return None
    m = lambda c: float(np.mean([r[c] for r in k if c in r]))
    return {'n': len(k), 'gt_hit': m('gt_hit'), 'gt_mm': m('gt_mm'),
            'hit': m('s2c_hit'), 'mm': m('s2c_mm')}


def f(r, c, d=2):
    return f'{float(r[c]):.{d}f}' if r and c in r and r[c] not in ('', 'nan') else ''


print('| Model | Clips | Rot ° ↓ | Fingers ° ↓ | Wrist xy cm ↓ | MPJPE mm ↓ | Key hit ↑ | Key dist mm ↓ '
      '| FGD ↓ | Smooth ↓ |')
print('|' + ' --- |' * 10)
gt = None
for name in ORDER + sorted(n for n in rows if n not in ORDER):
    r, k = rows.get(name), key(name)
    if r is None and k is None:
        continue
    gt = gt or k
    print(f"| {NICE.get(name, name)} | {r['clips'] if r else ''} | {f(r, 'rot_all_deg')} | "
          f"{f(r, 'rot_fingers_deg')} | {f(r, 'wrist_xy_cm')} | {f(r, 'mpjpe_rr_mm', 1)} | "
          f"{('%.2f' % k['hit']) if k else ''} | {('%.1f' % k['mm']) if k else ''} | "
          f"{f(r, 'paper_FGD', 3)} | {f(r, 'paper_Smooth', 3)} |")
if gt:
    print(f"| Ground truth (upper bound) | | 0 | 0 | 0 | 0 | {gt['gt_hit']:.2f} | {gt['gt_mm']:.1f} | 0 | 0 |")
print('| Paper Base HuBERT (their val) | | | | 3.4 | | | | 0.418 | 0.338 |')
print('| Paper Large HuBERT (their val) | | | | 3.0 | | | | 0.351 | 0.205 |')
print('\nKey-press columns: mean over clips with a good keyboard fit (RMS < 1 key).')
