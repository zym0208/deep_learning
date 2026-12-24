"""Report figures for the wrist experiments (no MANO), 300 dpi PNG.
  fig_wrist_traj.png    x(t) of the right wrist on 3 test clips: video, S2C, December stage 1, picks
  fig_wrist_bars.png    per configuration: right/left XY error and SD ratio (mean ± SD over seeds)
python figures_wrist.py --report $OUT/report_deployed --out figs [--show c04_lr_velmask c05_lr_velmask_amp1]
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--report", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--show", nargs="*", default=[], help="config names (seed 0 is drawn) for the trajectory plot")
ap.add_argument("--labels", nargs="*", default=[], help="legend labels for --show")
a = ap.parse_args()
R, O = Path(a.report), Path(a.out)
O.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

# trajectories
z = np.load(R / "traj_examples.npz", allow_pickle=True)
names = [str(n) for n in z["names"]]
series = [("S2C (pretrained)", "S2C", "#1f77b4"), ("c00_orig_s0", "Model 2 stage 1 (Dec.)", "#d62728")]
cols = ["#2ca02c", "#9467bd", "#ff7f0e"]
for k, cfg in enumerate(a.show):
    lab = a.labels[k] if k < len(a.labels) else cfg
    series.append((cfg + "_s0", lab, cols[k % len(cols)]))
n = min(3, len(z["clips"]))
fig, axs = plt.subplots(n, 1, figsize=(3.5, 1.35 * n + 0.8), sharex=True)
axs = np.atleast_1d(axs)
t = np.arange(z["gt"].shape[1]) / 30
for i in range(n):
    ax = axs[i]
    g = z["gt"][i]
    v = g[:, 0] > 0.999
    x = np.where(v, g[:, 1], np.nan) * 100
    ax.plot(t, x, color="k", lw=1.4, label="video")
    for key, lab, c in series:
        if key in names:
            p = z["pred"][names.index(key), i, :, 0] * 100
            ax.plot(t, p, color=c, lw=0.9, label=lab)
    ax.set_ylabel("x (cm)")
    ax.set_title(str(z["clips"][i]), fontsize=7, loc="left")
axs[-1].set_xlabel("time (s)")
h, l = axs[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.legend(h, l, fontsize=6, ncol=3, frameon=False, loc="lower center")
fig.savefig(O / "fig_wrist_traj.png", dpi=300)

# bars per configuration
rows = list(csv.DictReader(open(R / "wrist_by_config.csv")))
cfgs = sorted({r["system"] for r in rows})
fig, axs = plt.subplots(1, 2, figsize=(7.2, 0.22 * len(cfgs) + 1.0), sharey=True)
y = np.arange(len(cfgs))
for j, (metric, title) in enumerate((("xy_cm", "wrist XY error (cm)"), ("sd_x_ratio", "SD ratio x (model / video)"))):
    for h, off, c in (("right", -0.2, "#1f77b4"), ("left", 0.2, "#ff7f0e")):
        m = [next((float(r[metric]) for r in rows if r["system"] == g and r["hand"] == h), np.nan) for g in cfgs]
        s = [next((float(r.get(metric + "_sd") or 0) for r in rows if r["system"] == g and r["hand"] == h), 0) for g in cfgs]
        axs[j].barh(y + off, m, 0.38, xerr=s, color=c, label=h, error_kw=dict(lw=0.6))
    axs[j].set_title(title)
    if metric == "sd_x_ratio":
        axs[j].axvline(1, color="k", lw=0.6, ls="--")
axs[0].set_yticks(y)
axs[0].set_yticklabels(cfgs, fontsize=6)
axs[0].invert_yaxis()
axs[1].legend(frameon=False, fontsize=6)
fig.tight_layout()
fig.savefig(O / "fig_wrist_bars.png", dpi=300)
print("wrote", O / "fig_wrist_traj.png", O / "fig_wrist_bars.png")
