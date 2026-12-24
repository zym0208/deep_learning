"""Within-clip spread of the finger joint angles, raw / low-passed / high-passed, per sampling run.

For every run folder (<clip>_s2c.npz) and the video (<clip>_gt.npz of the first folder), per clip and hand:
  sd_raw   SD over the 240 frames of each finger axis-angle component (45 = 15 joints x 3, global
           orientation excluded), averaged over components (degrees)
  sd_low   the same after a zero-phase 4th-order Butterworth low-pass at --cutoff Hz (default 2 Hz)
  sd_high  SD of the residual (raw - low-passed): frame-to-frame jitter
The video row is only written for clips whose hand is valid in every frame.
    python spread.py --out spread.csv --ref REF_DIR RUN_DIR [RUN_DIR ...]
Pure numpy/scipy, no MANO, CPU, a few minutes.
"""
import argparse
import csv
import glob
import os

import numpy as np
from scipy.signal import butter, filtfilt

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--ref", required=True, help="1000-step reference folder")
ap.add_argument("--cutoff", type=float, default=2.0)
ap.add_argument("--fps", type=float, default=30.0)
ap.add_argument("runs", nargs="+")
a = ap.parse_args()
b, c = butter(4, a.cutoff / (a.fps / 2))


def stats(pose):                       # pose (T, 48) radians, first 3 = global orientation
    x = np.degrees(np.asarray(pose, float)[:, 3:48])
    lo = filtfilt(b, c, x, axis=0)
    return x.std(0).mean(), lo.std(0).mean(), (x - lo).std(0).mean()


rows = []
dirs = [("reference", a.ref)] + [(os.path.basename(os.path.normpath(d)), d) for d in a.runs]
clips = sorted(os.path.basename(f)[:-8] for f in glob.glob(os.path.join(a.ref, "*_s2c.npz")))
for name, d in dirs:
    for cl in clips:
        f = os.path.join(d, cl + "_s2c.npz")
        if not os.path.exists(f):
            continue
        p = np.load(f)
        for hand in ("right", "left"):
            rows.append([name, cl, hand, *stats(p[hand + "_pose"])])
for cl in clips:
    g = np.load(os.path.join(a.ref, cl + "_gt.npz"))
    for hand in ("right", "left"):
        if g["valid_" + hand].min() > 0 and len(g[hand + "_pose"]) == 240:
            rows.append(["video", cl, hand, *stats(g[hand + "_pose"])])
with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "clip", "hand", "sd_raw_deg", "sd_low_deg", "sd_high_deg"])
    w.writerows(rows)
print(len(rows), "rows ->", a.out, f"(cutoff {a.cutoff} Hz)")
