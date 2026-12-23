"""Column-width figures for the report from the shared evaluation's summary.csv.

    python report/final/make_figures.py /mnt/project-files/eval_speed/results_v1 report/final/figures

Writes fig_keyhit.png (key hit and timing lift) and fig_amplitude.png (movement ratios), 3.4 in wide,
fonts >= 7 pt at print size. Rows are drawn only for systems present in summary.csv; add new systems to
SYSTEMS (label, group) to show them.
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666"
# summary.csv config name -> (short label, kind)  kind: model | ref | video
SYSTEMS = [
    ("S2C pretrained", "S2C (released)", "model"),
    ("S2C fine-tuned (ft_real)", "S2C fine-tuned (Dec.)", "model"),
    ("Model 2", "Model 2", "model"),
    ("Model 2 + Self (control)", "M2 + Self", "model"),
    ("Model 2 + HCAA", "M2 + Cross (Dec. HCAA)", "model"),
    ("Static hands (oracle mean)", "Static (oracle mean)", "ref"),
    ("Video shifted 2 s", "Video shifted 2 s", "ref"),
    ("Video reference", "Video", "video"),
]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 7, "axes.edgecolor": "#b0b0b0", "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
})


def load(path):
    d = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            d[(r["config"], r["hand"], r["metric"])] = (float(r["mean"]), float(r["lo"]), float(r["hi"]))
    return d


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2, width=0.6)
    ax.grid(axis="x", color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)


def bars(ax, rows, key, color_of, fmt="{:.1f}", xmax=None, ref=None):
    y = list(range(len(rows)))[::-1]
    for yi, (cfg, label, kind) in zip(y, rows):
        m, lo, hi = key(cfg)
        ax.barh(yi, m, height=0.62, color=color_of(kind), edgecolor="white", linewidth=0.8)
        if hi > lo:
            ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.6)
        ax.text(max(hi, m, 0) + (xmax or 1) * 0.02, yi, fmt.format(m).replace("-", "\u2212"), va="center", fontsize=6.5, color=INK)
    if ref is not None:
        ax.axvline(ref, color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.axvline(0, color="#b0b0b0", lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([r[1] for r in rows])
    if xmax:
        ax.set_xlim(min(0, ax.get_xlim()[0]), xmax)
    style(ax)


def kind_color(kind):
    return {"model": BLUE, "ref": GREY, "video": INK}[kind]


def fig_keyhit(d, out):
    rows = [s for s in SYSTEMS if (s[0], "both", "key_hit_pct") in d]
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 2.15), sharey=True, gridspec_kw={"wspace": 0.12})
    bars(a, rows, lambda c: d[(c, "both", "key_hit_pct")], kind_color, xmax=100)
    a.set_title("Key hit at onset (%)", loc="left")
    bars(b, rows, lambda c: d[(c, "both", "key_lift_30")], kind_color, fmt="{:+.1f}", xmax=31)
    b.set_title("Timing lift Λ₁ₛ (pp)", loc="left")
    b.tick_params(axis="y", length=0)
    fig.savefig(out, dpi=400, bbox_inches="tight")
    plt.close(fig)


def fig_amplitude(d, out):
    rows = [s for s in SYSTEMS if s[2] == "model" and (s[0], "right", "wrist_sd_xy_mm_ratio") in d]
    panels = [("wrist_sd_xy_mm_ratio", "Wrist SD ÷ video"), ("finger_speed_degs_ratio", "Finger speed ÷ video")]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.85), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (metric, title) in zip(axes, panels):
        y = list(range(len(rows)))[::-1]
        for yi, (cfg, label, _) in zip(y, rows):
            for off, hand, col in ((0.17, "right", BLUE), (-0.17, "left", ORANGE)):
                m, lo, hi = d[(cfg, hand, metric)]
                ax.barh(yi + off, m, height=0.32, color=col, edgecolor="white", linewidth=0.6,
                        label=hand if yi == y[0] else None)
                ax.errorbar(m, yi + off, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=0.6,
                            capsize=1.2)
                ax.text(hi + 0.03, yi + off, f"{m:.2f}", va="center", fontsize=5.8, color=INK)
        ax.axvline(1, color=INK2, lw=0.7, ls=(0, (3, 2)))
        ax.set_yticks(y)
        ax.set_yticklabels([r[1] for r in rows])
        ax.set_xlim(0, 1.75)
        ax.set_title(title, loc="left")
        style(ax)
    axes[1].tick_params(axis="y", length=0)
    axes[0].legend(frameon=False, fontsize=6.5, loc="lower right", handlelength=1, borderaxespad=0.1)
    fig.savefig(out, dpi=400, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    d = load(src / "summary.csv")
    fig_keyhit(d, dst / "fig_keyhit.png")
    fig_amplitude(d, dst / "fig_amplitude.png")
    print("ok")
