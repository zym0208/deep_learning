"""Across-training-run statistics for the fusion ablation (from diag_hands.py CSVs).

    python seed_contrasts.py <dir with hcaa_<variant>_s<seed>_<final|best>_diag_hands.csv> --out seed_contrasts.md

For each run (variant, seed, checkpoint rule) the frame-weighted mean over the 197 test clips is
one observation. Per contrast A - B (same checkpoint rule) it reports the per-seed differences
(seed k of A minus seed k of B), whether their sign agrees across seeds, the mean difference with
a t-interval over seeds (df = n - 1; the seed is the unit, clips are averaged first), and the
across-seed SD of each variant. With two seeds the t-interval uses t(0.975, 1) = 12.71 and is very
wide by construction; the SD and the sign agreement are the informative parts.
"""
import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np
from scipy import stats

METRICS = [("glob_deg", "frames"), ("fingers_deg", "frames"), ("rot_all_deg", "frames"),
           ("off_deg", "frames"), ("copy_beta", "both_frames")]
CONTRASTS = [("cross", "self"), ("gated", "self"), ("gated", "cross"), ("s2cdiff", "self"),
             ("self", "baseline"), ("cross", "baseline"), ("gated", "baseline")]


def load(d):
    out = {}
    for f in glob.glob(os.path.join(d, "hcaa_*_s*_*_diag_hands.csv")):
        m = re.match(r"hcaa_(\w+?)_s(\d+)_(final|best)_diag_hands\.csv", os.path.basename(f))
        if not m:
            continue
        v, s, rule = m.group(1), int(m.group(2)), m.group(3)
        acc = defaultdict(lambda: [0.0, 0.0])
        for r in csv.DictReader(open(f)):
            for k, wk in METRICS:
                x, w = float(r[k]), float(r[wk])
                if np.isfinite(x) and w > 0:
                    acc[(r["hand"], k)][0] += x * w
                    acc[(r["hand"], k)][1] += w
        out[(v, s, rule)] = {key: a / b for key, (a, b) in acc.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out", default="seed_contrasts.md")
    a = ap.parse_args()
    runs = load(a.dir)
    L = ["# Fusion ablation over training runs (frame-weighted, 197 test clips)", ""]
    for rule in ("final", "best"):
        L += [f"## Checkpoint rule: {rule}", "", "### Per run", "",
              "| variant | seed | " + " | ".join(f"{h} {k}" for h in ("right", "left") for k, _ in METRICS) + " |",
              "|---" * (2 + 2 * len(METRICS)) + "|"]
        for (v, s, r) in sorted(k for k in runs if k[2] == rule):
            L.append(f"| {v} | {s} | " + " | ".join(f"{runs[(v, s, r)].get((h, k), np.nan):.2f}"
                                                    for h in ("right", "left") for k, _ in METRICS) + " |")
        L += ["", "### Variant mean (SD over seeds, n)", "",
              "| variant | n | " + " | ".join(f"{h} {k}" for h in ("right", "left") for k, _ in METRICS) + " |",
              "|---" * (2 + 2 * len(METRICS)) + "|"]
        for v in ("baseline", "self", "cross", "gated", "s2cdiff"):
            seeds = sorted(s for (vv, s, r) in runs if vv == v and r == rule)
            if not seeds:
                continue
            cells = []
            for h in ("right", "left"):
                for k, _ in METRICS:
                    x = np.array([runs[(v, s, rule)][(h, k)] for s in seeds])
                    cells.append(f"{x.mean():.2f}" + (f" ({x.std(ddof=1):.2f})" if len(x) > 1 else ""))
            L.append(f"| {v} | {len(seeds)} | " + " | ".join(cells) + " |")
        L += ["", "### Contrasts A - B: per-seed differences; mean [95% t-interval over seeds]; sign agreement", "",
              "| A - B | hand | " + " | ".join(k for k, _ in METRICS) + " |", "|---" * (2 + len(METRICS)) + "|"]
        for A, B in CONTRASTS:
            seeds = sorted(set(s for (v, s, r) in runs if v == A and r == rule) &
                           set(s for (v, s, r) in runs if v == B and r == rule))
            if not seeds:
                continue
            for h in ("right", "left"):
                cells = []
                for k, _ in METRICS:
                    d = np.array([runs[(A, s, rule)][(h, k)] - runs[(B, s, rule)][(h, k)] for s in seeds])
                    txt = "/".join(f"{x:+.2f}" for x in d)
                    if len(d) > 1:
                        half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
                        agree = "same sign" if (np.all(d > 0) or np.all(d < 0)) else "sign flips"
                        txt += f"; {d.mean():+.2f} [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}]; {agree}"
                    cells.append(txt)
                L.append(f"| {A} - {B} (seeds {','.join(map(str, seeds))}) | {h} | " + " | ".join(cells) + " |")
        L.append("")
    # checkpoint rule within a run
    L += ["## Same run, best-validation minus final step", "", "| run | " +
          " | ".join(f"{h} {k}" for h in ("right", "left") for k, _ in METRICS[:2]) + " |", "|---" * 5 + "|"]
    for (v, s, r) in sorted(k for k in runs if k[2] == "best"):
        if (v, s, "final") in runs:
            L.append(f"| {v} s{s} | " + " | ".join(f"{runs[(v, s, 'best')][(h, k)] - runs[(v, s, 'final')][(h, k)]:+.2f}"
                                                   for h in ("right", "left") for k, _ in METRICS[:2]) + " |")
    open(a.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
