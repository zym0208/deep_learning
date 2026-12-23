"""Summarise diag_hands.py CSVs over training seeds, with paired clip-bootstrap intervals.

    python diag_summary.py run1/diag_hands.csv run2/diag_hands.csv ... \
        --compare cross:self gated:self gated:cross --out diag_summary.md

Per variant and hand: frame-weighted mean of each metric for every seed, then mean +- SD over
seeds. For each comparison A:B, per-clip values are first averaged over the seeds of each
variant, then the frame-weighted difference A - B gets a 95% percentile interval from 10,000
paired clip-bootstrap resamples (seed 20261223, as in experiments/unified_eval). With fewer than
two seeds per variant the interval covers clip variation only.
"""
import argparse
import csv
from collections import defaultdict

import numpy as np

METRICS = ["glob_deg", "fingers_deg", "rot_all_deg", "off_deg", "resid_deg", "ex", "ey", "ez", "jit_pred", "gap_pred", "copy_deg",
           "copy_minus_own", "copy_beta"]
GT_METRICS = ["jit_gt", "gap_gt"]
PAIRWISE = {"gap_pred", "gap_gt", "copy_deg", "copy_minus_own", "copy_beta"}


def load(paths):
    rows = []
    for p in paths:
        for r in csv.DictReader(open(p)):
            for k, v in r.items():
                if k not in ("variant", "seed", "clip", "hand"):
                    r[k] = float(v) if v not in ("", "nan") else np.nan
            r["copy_minus_own"] = r["copy_deg"] - r["own_both_deg"]
            rows.append(r)
    return rows


def wmean(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    ok = np.isfinite(x) & (w > 0)
    return np.average(x[ok], weights=w[ok]) if ok.any() else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--compare", nargs="*", default=[])
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--out", default="diag_summary.md")
    a = ap.parse_args()
    rows = load(a.csv)
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    lines = ["# Wrist-orientation diagnostics (diag_hands.py)", ""]

    # (variant, hand) -> seed -> clip -> row
    tab = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        tab[(r["variant"], r["hand"])][r["seed"]][r["clip"]] = r

    for hand in ("right", "left"):
        lines += [f"## {hand} hand: mean over seeds (SD over seeds; n seeds)", "",
                  "| variant | n | " + " | ".join(METRICS + GT_METRICS) + " |",
                  "|---" * (len(METRICS) + len(GT_METRICS) + 2) + "|"]
        for v in variants:
            seeds = tab[(v, hand)]
            if not seeds:
                continue
            per_seed = []
            for s, clips in seeds.items():
                rs = list(clips.values())
                per_seed.append([wmean([r[m] for r in rs],
                                       [r["both_frames" if m in PAIRWISE else "frames"] for r in rs])
                                 for m in METRICS + GT_METRICS])
            ps = np.array(per_seed)
            cells = [f"{ps[:, j].mean():.2f}" + (f" ({ps[:, j].std(ddof=1):.2f})" if len(ps) > 1 else "")
                     for j in range(ps.shape[1])]
            lines.append(f"| {v} | {len(ps)} | " + " | ".join(cells) + " |")
        lines.append("")

    rng = np.random.default_rng(20261223)
    if a.compare:
        lines += ["## Paired differences A - B (clip bootstrap, 95% interval, per-clip values averaged over seeds)", "",
                  "| hand | A - B | " + " | ".join(METRICS) + " |", "|---" * (len(METRICS) + 2) + "|"]
    for hand in ("right", "left"):
        for comp in a.compare:
            A, B = comp.split(":")
            if not tab[(A, hand)] or not tab[(B, hand)]:
                continue
            clips = sorted(set.intersection(*[set(c) for c in tab[(A, hand)].values()],
                                            *[set(c) for c in tab[(B, hand)].values()]))
            idx = rng.integers(len(clips), size=(a.n_boot, len(clips)))
            cells = []
            for m in METRICS:
                wk = "both_frames" if m in PAIRWISE else "frames"
                avg = lambda V: np.nanmean([[tab[(V, hand)][s][c][m] for c in clips] for s in tab[(V, hand)]], 0)
                d = avg(A) - avg(B)
                w = np.array([tab[(A, hand)][next(iter(tab[(A, hand)]))][c][wk] for c in clips])
                ok = np.isfinite(d) & (w > 0)
                d, w = np.where(ok, d, 0.0), np.where(ok, w, 0.0)
                est = (d * w).sum() / w.sum()
                bw = w[idx]
                boot = (d[idx] * bw).sum(1) / bw.sum(1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                cells.append(f"{est:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            lines.append(f"| {hand} | {A} - {B} | " + " | ".join(cells) + " |")
    lines += ["", "glob_deg: wrist (global) orientation error; copy_minus_own: how much closer the "
              "prediction is to its own GT than to the other hand's GT (also shrinks with plain noise); copy_beta: pull of the wrist-orientation error toward the other hand's orientation (0 none, 1 full copy); "
              "gap_pred vs gap_gt: right-left orientation difference, predicted vs video."]
    open(a.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
