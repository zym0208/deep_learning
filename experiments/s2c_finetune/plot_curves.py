"""Report figures from the validation logs (static PNG, light background).

python plot_curves.py --runs $OUT/runs --out $OUT/report/figs
  fig_val_rotation.png  validation joint-angle error vs step per U-Net run (step 0 = released model)
  fig_val_denoise.png   fixed-noise validation diffusion loss vs step per run
  fig_legacy_noise.png  December-style validation, two independent repeats at the same weights (C1)
  fig_wrist.png         wrist-predictor fine-tuning: validation wrist error vs step (mask on / off)
"""
import argparse
import csv
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
LABELS = {'C1_dec': 'C1 December recipe (bs 2, lr 1e-5)', 'C2_bs16': 'C2 bs 16, lr 5e-6, EMA',
          'C3_sp': 'C3 = C2 + L2-SP', 'C4_cond': 'C4 audio encoder only', 'C5_posieval': 'C5 = C2 + clean conditions'}


def read(path):
    rows = list(csv.DictReader(open(path)))
    last = {}
    for r in rows:
        last[int(float(r['step']))] = r
    out = []
    for s in sorted(last):
        out.append({k: (float(v) if v not in ('', None) and k != 'saved_best' else None) for k, v in last[s].items()})
    return out


def style(ax, xlabel, ylabel):
    ax.spines[['top', 'right']].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=TEXT2, fontsize=10)
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=10)


def series_plot(runs, key, ylabel, title, path, ref_label='released model (step 0)'):
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    ref = None
    for i, (name, rows) in enumerate(runs):
        pts = [(r['step'], r[key]) for r in rows if r.get(key) is not None]
        if not pts:
            continue
        if pts[0][0] == 0:
            ref = pts[0][1] if ref is None else ref
        x, y = zip(*pts)
        ax.plot(x, y, color=SERIES[i], linewidth=2, marker='o', markersize=4, label=LABELS.get(name, name))
    if ref is not None:
        ax.axhline(ref, color=TEXT2, linewidth=1.2, linestyle='--')
        ax.annotate(ref_label, xy=(ax.get_xlim()[1], ref), xytext=(-4, 4), textcoords='offset points',
                    ha='right', fontsize=8, color=TEXT2)
    style(ax, 'fine-tuning step', ylabel)
    ax.set_title(title, color=TEXT, fontsize=11, loc='left')
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print('wrote', path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = []
    for f in sorted(glob.glob(os.path.join(a.runs, 'C*', 'val_log.csv'))):
        runs.append((os.path.basename(os.path.dirname(f)), read(f)))
    if runs:
        series_plot(runs, 'rot_r', 'right-hand joint-angle error (deg)',
                    'Validation error during U-Net fine-tuning (79 videos, fixed seeds)',
                    os.path.join(a.out, 'fig_val_rotation.png'))
        dn = [(n, [dict(r, d=r.get('denoise_ema') if r.get('denoise_ema') is not None else r.get('denoise_raw')) for r in rows])
              for n, rows in runs]
        series_plot(dn, 'd', 'diffusion loss at fixed (t, noise)', 'Validation diffusion loss (weights that are evaluated)',
                    os.path.join(a.out, 'fig_val_denoise.png'))
    c1 = dict(runs).get('C1_dec')
    if c1 and any(r.get('legacy_0') is not None for r in c1):
        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
        for k in range(2):
            pts = [(r['step'], r.get(f'legacy_{k}')) for r in c1 if r.get(f'legacy_{k}') is not None]
            if pts:
                x, y = zip(*pts)
                ax.plot(x, y, color=SERIES[k], linewidth=2, marker='o', markersize=4,
                        label=f'December validation, repeat {k + 1} (same weights)')
        style(ax, 'fine-tuning step', 'December validation loss (L1 + velocity)')
        ax.set_title('Run C1: two draws of the December validation at identical weights', color=TEXT, fontsize=11, loc='left')
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, 'fig_legacy_noise.png'))
        plt.close(fig)
    wp = os.path.join(a.runs, 'posi_head', 'val_log.csv')
    if os.path.exists(wp):
        rows = read(wp)
        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
        for i, (k, lab) in enumerate([('wrist_r_maskon', 'right hand, mask on (upstream inference)'),
                                       ('wrist_r_maskoff', 'right hand, mask off'),
                                       ('wrist_l_maskon', 'left hand, mask on')]):
            x = [r['step'] for r in rows]
            ax.plot(x, [r[k] for r in rows], color=SERIES[i], linewidth=2, label=lab)
        ax.axhline(rows[0]['wrist_r_maskon'], color=TEXT2, linewidth=1.2, linestyle='--')
        style(ax, 'fine-tuning step', 'wrist XY error (cm)')
        ax.set_title('Wrist-predictor fine-tuning: validation wrist error', color=TEXT, fontsize=11, loc='left')
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, 'fig_wrist.png'))
        plt.close(fig)
        print('wrote fig_wrist.png')


if __name__ == '__main__':
    main()
