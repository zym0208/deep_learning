"""Check that the unified evaluation reproduces the December numbers (experiments/eval_results/
Matched_results.csv and experiments/ablation/comparison.csv) for the motion metrics that did not
change definition. Key hits are expected to differ a little: every system is now scored on the
same onsets (fingertips of a hand count only where the video tracker found that hand)."""
import csv
import sys
from pathlib import Path

OLD = {  # right hand, 196 clips, 45,549 frames: rotation, fingers, wrist XY cm, MPJPE-RR mm, key hit %
    "S2C pretrained": (11.030834, 10.620517, 4.300692, 21.275851, 54.019032),
    "S2C fine-tuned (ft_real)": (11.819521, 11.412417, 4.300692, 22.28755, 52.466354),
    "Model 2": (16.464449, 16.092845, 4.87584, 27.95586, 44.014393),
    "Model 2 + HCAA": (15.787396, 15.056582, 4.87584, 31.46354, 44.920196),
    "Model 2 + Self (control)": (15.665098, 15.200802, 4.87584, 28.758436, 44.763746),
    "Video reference": (None, None, None, None, 79.169509),
}
METRICS = ("rot_all_deg", "rot_fingers_deg", "wrist_xy_cm", "mpjpe_rr_mm", "key_hit_pct")
summary = Path(sys.argv[1] if len(sys.argv) > 1 else "results/report/summary.csv")
new = {}
for r in csv.DictReader(open(summary)):
    hand_ok = r["hand"] == ("both" if r["metric"] == "key_hit_pct" else "right")
    if hand_ok:
        new[(r["config"], r["metric"])] = float(r["mean"])
bad = 0
for model, vals in OLD.items():
    for m, old in zip(METRICS, vals):
        if old is None or (model, m) not in new:
            continue
        v = new[(model, m)]
        tol = 1.0 if m == "key_hit_pct" else 1e-3 * max(1, abs(old))
        ok = abs(v - old) <= tol
        bad += (not ok) and m != "key_hit_pct"
        print(f"{'ok ' if ok else 'DIFF'} {model:28s} {m:16s} old {old:9.4f} new {v:9.4f}")
print("REPRODUCED" if bad == 0 else f"{bad} motion metrics differ")
sys.exit(1 if bad else 0)
