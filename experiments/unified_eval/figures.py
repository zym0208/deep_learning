"""Report figures from the unified-evaluation outputs (no MANO, no predictions needed).

    python figures.py --results results [--out results/report/fig] [--models "S2C pretrained,Model 2 + HCAA"]

  amplitude.png      movement amplitude (model ÷ video) with 95% intervals, wrist SD / wrist speed / finger speed
  wrist_scatter.png  per-clip wrist SD, model against video, for up to three models
  keyhit_tol.png     key-hit rate against tolerance for the main models, the video and the baselines
  speed.png          sampling study: quality against network evaluations per clip (if speed runs were evaluated)
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

C = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]      # categorical slots 1, 2, 3, 7 (validated)
GREY, INK, INK2 = "#999999", "#191919", "#666666"


def rows(p):
    if not Path(p).exists():
        return []
    out = []
    for r in csv.DictReader(open(p)):
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
        out.append(r)
    return out


def style(ax):
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#b3b3b3")
    ax.spines["bottom"].set_color("#b3b3b3")
    ax.tick_params(colors=INK2, labelsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--models", default=None, help="comma-separated configs for the amplitude/scatter figures")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9})
    res = Path(a.results)
    out = Path(a.out or res / "report" / "fig")
    out.mkdir(parents=True, exist_ok=True)
    summ = rows(res / "report" / "summary.csv")
    S = {(r["config"], r["hand"], r["metric"]): r for r in summ}
    configs = list(dict.fromkeys(r["config"] for r in summ if r["metric"] == "rot_all_deg"))
    main_models = [m.strip() for m in a.models.split(",")] if a.models else \
        [c for c in configs if "@" not in c and not c.startswith(("Static", "Video"))][:8]

    # ---------------------------------------------------------------- amplitude bars
    mets = [("wrist_sd_xy_mm_ratio", "Wrist SD"), ("wrist_speed_cms_ratio", "Wrist speed"),
            ("finger_speed_degs_ratio", "Finger angular speed")]
    have = [m for m in main_models if (m, "right", mets[0][0]) in S]
    if have:
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 0.42 * len(have) + 1.3), dpi=200, sharey=True)
        y = np.arange(len(have))[::-1]
        for ax, (k, title) in zip(axes, mets):
            v = np.array([S[(m, "right", k)]["mean"] for m in have])
            lo = np.array([S[(m, "right", k)]["lo"] for m in have])
            hi = np.array([S[(m, "right", k)]["hi"] for m in have])
            ax.barh(y, v, height=0.6, color=C[0], zorder=2)
            ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="none", ecolor=INK, elinewidth=1, capsize=2, zorder=3)
            ax.axvline(1, color=GREY, ls="--", lw=1, zorder=1)
            xmax = max(1.25, float(np.nanmax(hi)) * 1.2)
            for yi, vi, hii in zip(y, v, hi):
                ax.text(max(hii, vi, 0) + 0.02 * xmax, yi, f"{vi:.2f}", va="center", fontsize=7, color=INK)
            ax.set_title(title, fontsize=9, loc="left", color=INK)
            ax.set_xlim(0, xmax)
            from matplotlib.ticker import MaxNLocator
            ax.xaxis.set_major_locator(MaxNLocator(4))
            style(ax)
            ax.grid(False)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(have, fontsize=8)
        axes[1].set_xlabel("Model ÷ video, right hand (1 = as much movement as the video; 95% CI)", fontsize=8, color=INK2)
        fig.tight_layout()
        fig.savefig(out / "amplitude.png")
        plt.close(fig)

    # ---------------------------------------------------------------- per-clip wrist SD scatter
    per = {}
    for d in (res / "models").iterdir():
        meta = json.loads((d / "meta.json").read_text())
        per.setdefault(meta.get("config", meta["name"]), d)
    sc, seen = [], []
    for m in main_models:                    # models sharing one wrist predictor are drawn once
        if m not in per or len(sc) == 3:
            continue
        sig = tuple(round(x["wrist_sd_xy_mm_pred"], 3) for x in rows(per[m] / "motion.csv") if x["hand"] == "right")
        if sig not in seen:
            seen.append(sig)
            sc.append(m)
    if sc:
        fig, ax = plt.subplots(figsize=(4.2, 4.0), dpi=200)
        mx = 0
        for col, m in zip(C, sc):
            r = [x for x in rows(per[m] / "motion.csv") if x["hand"] == "right"]
            g = np.array([x["wrist_sd_xy_mm_gt"] for x in r])
            p = np.array([x["wrist_sd_xy_mm_pred"] for x in r])
            mx = max(mx, np.nanmax(g), np.nanmax(p))
            ax.scatter(g, p, s=14, color=col, edgecolor="white", linewidth=0.6, label=m, zorder=3)
        ax.plot([0, mx], [0, mx], color=GREY, ls="--", lw=1, zorder=1)
        ax.text(mx * 0.98, mx * 0.93, "model = video", ha="right", fontsize=7, color=INK2)
        ax.set_xlabel("Video wrist SD in x-y per clip (mm)")
        ax.set_ylabel("Model wrist SD in x-y per clip (mm)")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
        style(ax)
        fig.tight_layout()
        fig.savefig(out / "wrist_scatter.png")
        plt.close(fig)

    # ---------------------------------------------------------------- key-hit tolerance
    curves = rows(res / "report" / "keys_curves.csv")
    tol = defaultdict(list)
    for r in curves:
        if r["kind"] == "tol":
            tol[r["system"]].append((r["x"], r["hit"]))
    pick = [m for m in main_models if m in tol][:3]
    if pick:
        fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=200)
        for col, m in zip(C, pick):
            xs, ys = zip(*sorted(tol[m]))
            ax.plot(xs, ys, color=col, lw=2, marker="o", ms=4.5, mec="white", label=m, zorder=3)
        for m, ls in (("Video reference", "-"), ("Static hands (oracle mean)", ":"), ("Video shifted 2 s", "--")):
            if m in tol:
                xs, ys = zip(*sorted(tol[m]))
                ax.plot(xs, ys, color=INK if m == "Video reference" else GREY, ls=ls, lw=1.5, label=m, zorder=2)
        ax.set_xlabel("Tolerance along the keyboard (white-key widths)")
        ax.set_ylabel("Onsets with a fingertip on the key (%)")
        ax.set_ylim(0, 100)
        ax.legend(frameon=False, fontsize=7, loc="lower right")
        style(ax)
        fig.tight_layout()
        fig.savefig(out / "keyhit_tol.png")
        plt.close(fig)

    # ---------------------------------------------------------------- key-hit level and timing lift
    lift = [m for m in main_models + ["Static hands (oracle mean)", "Video shifted 2 s", "Video reference"]
            if (m, "both", "key_lift_30") in S]
    if lift:
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 0.36 * len(lift) + 1.3), dpi=200, sharey=True)
        y = np.arange(len(lift))[::-1]
        for ax, (k, title, unit) in zip(axes, [("key_hit_pct", "Key hit at the onset", "% of onsets"),
                                                ("key_lift_30", "Timing lift: at onset − 1 s away", "percentage points")]):
            v = np.array([S[(m, "both", k)]["mean"] for m in lift])
            lo = np.array([S[(m, "both", k)]["lo"] for m in lift])
            hi = np.array([S[(m, "both", k)]["hi"] for m in lift])
            cols = [INK if m == "Video reference" else (GREY if m.startswith(("Static", "Video shifted")) else C[0]) for m in lift]
            ax.barh(y, v, height=0.6, color=cols, zorder=2)
            ok = np.isfinite(lo)
            ax.errorbar(v[ok], y[ok], xerr=[(v - lo)[ok], (hi - v)[ok]], fmt="none", ecolor=INK, elinewidth=1, capsize=2, zorder=3)
            xmax = float(np.nanmax(np.where(ok, hi, v))) * 1.18
            for yi, vi, hii in zip(y, v, np.where(ok, hi, v)):
                ax.text(max(hii, vi, 0) + 0.02 * xmax, yi, f"{vi:.1f}", va="center", fontsize=7, color=INK)
            ax.axvline(0, color="#b3b3b3", lw=0.8)
            ax.set_xlim(min(0, float(np.nanmin(lo[ok])) * 1.2 if ok.any() else 0), xmax)
            ax.set_title(title, fontsize=9, loc="left")
            ax.set_xlabel(unit, fontsize=8, color=INK2)
            style(ax)
            ax.grid(False)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(lift, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "keyhit_lift.png")
        plt.close(fig)

    # ---------------------------------------------------------------- sampling speed
    # x = network evaluations per clip (device-independent; seconds = NFE x time per evaluation)
    sp = []
    for d in (res / "models").iterdir():
        meta = json.loads((d / "meta.json").read_text())
        if meta.get("steps") and meta.get("sampler") and meta.get("amp", "none") == "none":
            sp.append(meta)
    if sp:
        fams = defaultdict(list)
        for m in sp:
            fams[(m["model"], m["sampler"], m["spacing"])].append(m)
        STY = {("ddpm", "official"): (C[0], "-", "DDPM, respaced (stochastic)"),
               ("ddim", "official"): (C[1], "-", "DDIM (deterministic)"),
               ("ddim", "logsnr"): (C[1], ":", "DDIM, log-SNR grid"),
               ("dpmpp2m", "logsnr"): (C[2], "-", "DPM-Solver++(2M), log-SNR grid"),
               ("dpmpp2m", "uniform"): (C[3], "-", "DPM-Solver++(2M), uniform to t=0")}
        panels = [("rot_all_deg", "Rotation error (°)", (None, 19)), ("jerk_ratio", "Jerk ÷ video", (0, 6.5)),
                  ("key_hit_pct", "Key hit (%)", (None, None))]
        models = sorted({k[0] for k in fams})
        fig, axes = plt.subplots(len(models), 3, figsize=(7.6, 2.5 * len(models) + 0.6), dpi=200, squeeze=False)
        for i, model in enumerate(models):
            for j, (k, title, ylim) in enumerate(panels):
                ax = axes[i, j]
                ref = None
                for key, ms_ in sorted(fams.items()):
                    if key[0] != model:
                        continue
                    pts = []
                    for m in ms_:
                        r = S.get((m["config"], "both" if k == "key_hit_pct" else "right", k))
                        if r:
                            pts.append((m["steps"], r["mean"]))
                    if not pts:
                        continue
                    pts = sorted(set(pts))
                    if key[1] == "official":
                        ref = pts[0]
                        continue
                    col, ls, lab = STY.get(key[1:], (GREY, "-", "/".join(key[1:])))
                    xs, ys = zip(*pts)
                    ax.plot(xs, ys, color=col, ls=ls, lw=1.6, marker="o", ms=4, mec="white", label=lab, zorder=3)
                    if ylim[1] is not None:
                        for x_, y_ in pts:
                            if y_ > ylim[1]:
                                ax.annotate(f"{y_:.1f} ↑", (x_, ylim[1]), textcoords="offset points", xytext=(0, -9),
                                            fontsize=6, ha="center", color=INK2)
                if ref:
                    ax.axhline(ref[1], color=INK, lw=0.8, ls="--", zorder=1)
                    ax.scatter([ref[0]], [ref[1]], marker="s", s=26, color=INK, zorder=4, label="official, 1000 steps")
                ax.set_xscale("log")
                ax.set_xlim(4, 1500)
                if k == "rot_all_deg":       # rotation axis fitted per model, capped at 19° (higher points annotated)
                    ys = [y for ln in ax.get_lines() for y in ln.get_ydata()] + ([ref[1]] if ref else [])
                    ylim = (None, min(ylim[1], max(ys) + 0.4)) if ys else ylim
                ax.set_ylim(*ylim)
                ax.set_title(title, fontsize=8, loc="left", color=INK)
                ax.set_xlabel("Network evaluations per clip", fontsize=7)
                style(ax)
            axes[i, 0].set_ylabel(model, fontsize=7, color=INK2)
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=6.5)
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        fig.savefig(out / "speed.png")
        plt.close(fig)
    print("figures ->", out, sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
