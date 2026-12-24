"""Figure for the report: per-seed wrist-orientation and finger errors of the Model 2 variants.

    python plot_seeds.py run1/diag_hands.csv ... --dec diag_dec.csv --out fig_hcaa_seeds.png

Small multiples (right/left hand x wrist orientation/fingers). Each filled dot is one training
seed (final step, batched sampler); the bar is the mean over seeds. Hollow diamonds are the
December single runs (best-validation checkpoint, per-clip sampler), drawn for reference.
Frame-weighted means over the 197 test clips, as in diag_summary.py.
"""
import argparse
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ORDER = ["baseline", "self", "cross", "gated", "s2cdiff"]
LABEL = {"baseline": "Model 2", "self": "Self\n(control)", "cross": "Cross\n(HCAA)", "gated": "Gated\n(ours)",
         "s2cdiff": "S2C diff-\nattention"}
PANELS = [("right", "glob_deg", "Right wrist orientation"), ("left", "glob_deg", "Left wrist orientation"),
          ("right", "fingers_deg", "Right fingers"), ("left", "fingers_deg", "Left fingers")]
INK, MUTED, GRID, SERIES = "#191919", "#666666", "#e5e5e5", "#257de0"


def per_run(paths):
    """(variant, seed, hand, metric) -> frame-weighted mean"""
    acc = defaultdict(lambda: [0.0, 0.0])
    for p in paths:
        for r in csv.DictReader(open(p)):
            w = float(r["frames"])
            for m in ("glob_deg", "fingers_deg"):
                x = float(r[m])
                if np.isfinite(x) and w > 0:
                    a = acc[(r["variant"], r["seed"], r["hand"], m)]
                    a[0] += x * w; a[1] += w
    return {k: v[0] / v[1] for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--dec", default=None, help="diag_hands CSV of the December runs (variants baseline/self/cross)")
    ap.add_argument("--alt", nargs="*", default=[], help="same runs at another checkpoint (hollow circles)")
    ap.add_argument("--alt_label", default="best-validation checkpoint")
    ap.add_argument("--out", default="fig_hcaa_seeds.png")
    a = ap.parse_args()
    runs = per_run(a.csv)
    dec = per_run([a.dec]) if a.dec else {}
    alt = per_run(a.alt) if a.alt else {}
    variants = [v for v in ORDER if any(k[0] == v for k in runs)]

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.8), sharex=True)
    for ax, (hand, m, title) in zip(axes.flat, PANELS):
        for i, v in enumerate(variants):
            ys = [val for (vv, s, h, mm), val in runs.items() if vv == v and h == hand and mm == m]
            if not ys:
                continue
            ax.plot([i - 0.22, i + 0.22], [np.mean(ys)] * 2, color=INK, lw=2, solid_capstyle="round", zorder=3)
            jitter = np.linspace(-0.08, 0.08, len(ys)) if len(ys) > 1 else [0.0]
            ax.scatter(np.array(jitter) + i, ys, s=34, color=SERIES, edgecolor="white", linewidth=1.5, zorder=4)
            al = [val for (vv, s, h, mm), val in alt.items() if vv == v and h == hand and mm == m]
            if al:
                ax.scatter(np.linspace(-0.08, 0.08, len(al)) + i + 0.3 if len(al) > 1 else [i + 0.3], al, s=34,
                           facecolor="white", edgecolor=SERIES, linewidth=1.4, zorder=4)
            d = [val for (vv, s, h, mm), val in dec.items() if vv == v and h == hand and mm == m]
            if d:
                ax.scatter([i + 0.3], d, s=34, marker="D", facecolor="white", edgecolor=MUTED, linewidth=1.2, zorder=4)
        ax.set_title(title, color=INK, fontsize=9, loc="left")
        ax.set_ylabel("error (deg)")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels([LABEL[v] for v in variants])
        ax.set_xlim(-0.5, len(variants) - 0.4)
    h1 = plt.Line2D([], [], marker="o", ls="", color=SERIES, markeredgecolor="white", markersize=6, label="seeded run (step 19999)")
    h2 = plt.Line2D([], [], color=INK, lw=2, label="mean over seeds")
    handles = [h1, h2]
    if alt:
        handles.append(plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=SERIES,
                                  markersize=6, label=f"same run, {a.alt_label}"))
    if dec:
        handles.append(plt.Line2D([], [], marker="D", ls="", markerfacecolor="white", markeredgecolor=MUTED,
                                  markersize=6, label="December run (best-val checkpoint)"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(a.out, dpi=200)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
