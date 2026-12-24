"""Paired ratios of within-clip finger-angle spread (spread.py output) to the 1000-step reference.

    python spread_report.py spread_hcaa.csv [spread_self.csv ...] --out spread_ratios.md
Per run, hand and measure (raw / low-passed / jitter): geometric mean over clips of SD_run / SD_reference,
95% paired clip-bootstrap interval (10,000 resamples, seed 20261223). Video row: clips with the hand
valid in every frame.
"""
import argparse
import re

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("csv", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--hands", default="right,left")
a = ap.parse_args()
MEAS = [("sd_raw_deg", "raw"), ("sd_low_deg", "< 2 Hz"), ("sd_high_deg", "jitter (> 2 Hz)")]


def key(run):
    m = re.match(r"\w+?_(\w+?)_(\w+?)_(\d+)_s(\d+)", run)
    return (m.group(1), m.group(2), int(m.group(3)), int(m.group(4))) if m else (run, "", 0, 0)


L, rows = [], []
for f in a.csv:
    d = pd.read_csv(f)
    L += [f"## {f.split('/')[-1]}", "",
          "Geometric mean over clips of SD(run) / SD(1000-step reference), 95% paired clip-bootstrap interval. "
          "SD: within-clip SD of the 45 finger axis-angle components (averaged), raw, after a zero-phase 2 Hz "
          "low-pass, and of the high-pass residual. Reference SD in degrees in the first row.", ""]
    for hand in a.hands.split(","):
        h = d[d.hand == hand]
        ref = h[h.run == "reference"].set_index("clip")
        L += [f"### {hand} hand", "", "| Run | " + " | ".join(n for _, n in MEAS) + " |", "|---|" + "---|" * len(MEAS)]
        L.append("| reference (deg) | " + " | ".join(f"{ref[c].mean():.2f}" for c, _ in MEAS) + " |")
        runs = sorted((r for r in h.run.unique() if r != "reference"), key=lambda r: (r == "video", key(r)))
        rng = np.random.default_rng(20261223)
        for r in runs:
            x = h[h.run == r].set_index("clip")
            cl = x.index.intersection(ref.index)
            idx = rng.integers(0, len(cl), (10000, len(cl)))
            cells = []
            for c, n in MEAS:
                lr = np.log(x.loc[cl, c].values / ref.loc[cl, c].values)
                m = np.exp(lr.mean()); lo, hi = np.exp(np.percentile(lr[idx].mean(1), [2.5, 97.5]))
                cells.append(f"{m:.2f} [{lo:.2f}, {hi:.2f}]")
                rows.append(dict(file=f, hand=hand, run=r, measure=n, ratio=m, lo=lo, hi=hi, clips=len(cl)))
            L.append(f"| {r}{' (' + str(len(cl)) + ' clips)' if r == 'video' else ''} | " + " | ".join(cells) + " |")
        L.append("")
open(a.out, "w").write("\n".join(L) + "\n")
pd.DataFrame(rows).to_csv(a.out.rsplit(".", 1)[0] + ".csv", index=False)
print("\n".join(L))
