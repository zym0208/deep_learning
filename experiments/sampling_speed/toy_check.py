"""Analytic check of the samplers (report figure): Gaussian data x0 ~ N(0.3, 0.1^2), cosine
schedule T = 1000, exact posterior-mean denoiser. A correct sampler returns SD 0.1 for any step
count it can integrate accurately; the ratio sample SD / data SD shows how much variation a sampler
loses with few steps, independent of any trained network.

    python toy_check.py --out toy        -> toy/toy_sd.csv, toy/toy_sd.png
"""
import argparse
import csv
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import samplers as S  # noqa: E402

MU, SD = 0.3, 0.1
STEPS = (5, 10, 15, 25, 50, 100, 250, 1000)
CURVES = [("ddpm", "official", "DDPM, official grid"), ("ddim", "official", "DDIM, official grid"),
          ("ddim", "logsnr", "DDIM, log-SNR grid"), ("dpmpp2m", "logsnr", "DPM-Solver++(2M), log-SNR grid")]
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]     # reference categorical slots 1, 2, 3, 7


def cosine_ab(T=1000, s=0.008):
    x = torch.linspace(0, T, T + 1, dtype=torch.float64)
    ab = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
    ab = ab / ab[0]
    return torch.cumprod(1 - torch.clip(1 - ab[1:] / ab[:-1], 0, 0.999), 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="toy")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ab = cosine_ab()
    sched = S.Schedule(ab)

    def denoise(x, t):
        al, v = ab[t].sqrt(), 1 - ab[t]
        return (MU + al * SD ** 2 / (al ** 2 * SD ** 2 + v) * (x - al * MU)).float().clamp(-1, 1)

    rows = []
    for name, spacing, label in CURVES + [("dpmpp2m", "official", "DPM-Solver++(2M), official grid"),
                                          ("dpmpp2m", "uniform", "DPM-Solver++(2M), uniform to t=0")]:
        for k in STEPS:
            g = torch.Generator().manual_seed(0)
            x = S.run(name, denoise, sched, torch.randn(50000, 4, generator=g), k, generator=g, spacing=spacing)
            rows.append(dict(sampler=name, spacing=spacing, label=label, steps=k,
                             mean=x.mean().item(), sd_ratio=x.std().item() / SD))
    with open(os.path.join(a.out, "toy_sd.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#b3b3b3", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
    ax.axhline(1.0, color="#999999", lw=1, ls="--", zorder=1)
    ax.text(5.2, 1.015, "data SD", color="#666666", fontsize=8, va="bottom")
    for (name, spacing, label), col in zip(CURVES, COLORS):
        pts = [(r["steps"], r["sd_ratio"]) for r in rows if r["sampler"] == name and r["spacing"] == spacing]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=col, lw=2, marker="o", ms=4.5, mec="white", mew=1, label=label, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks(STEPS)
    ax.set_xticklabels([str(s) for s in STEPS])
    ax.set_xlabel("Network evaluations per sample (steps)")
    ax.set_ylabel("Sample SD ÷ data SD")
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Exact denoiser, Gaussian toy data: variation kept by each sampler", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "toy_sd.png"))
    for r in rows:
        if r["steps"] in (10, 15, 25, 1000):
            print(f"{r['label']:36s} {r['steps']:5d}  SD ratio {r['sd_ratio']:.3f}")


if __name__ == "__main__":
    main()
