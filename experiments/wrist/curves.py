"""Training curves of the stage 1 runs (seed 0 of each config) -> curves.csv and curves.png.
python curves.py --runs $OUT/runs --out $OUT/report_deployed
"""
import argparse
import csv
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
rows = []
for lg in sorted(Path(a.runs).glob("*_s0/log.jsonl")):
    for line in open(lg):
        r = json.loads(line)
        if "val_metrics" not in r:
            continue
        vm = r["val_metrics"]["right"]
        rows.append(dict(config=lg.parent.name[:-3], it=r["it"], train_total=r["train_total"],
                         train_rec=r["train_rec"], val_rec=r.get("val_rec"), val_vel=r.get("val_vel"),
                         val_xy_cm=vm["xy_cm"], val_sd_x_ratio=vm["std_x_ratio"], val_corr_x=vm["corr_x"]))
Path(a.out).mkdir(parents=True, exist_ok=True)
with open(Path(a.out) / "curves.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for cfg in dict.fromkeys(r["config"] for r in rows):
        rr = [r for r in rows if r["config"] == cfg]
        for k, key in enumerate(("train_rec", "val_xy_cm", "val_sd_x_ratio")):
            ax[k].plot([r["it"] for r in rr], [r[key] for r in rr], label=cfg)
    for k, t in enumerate(("train position L1 (normalised)", "valid right-wrist XY error (cm)",
                           "valid right-wrist SD ratio (x)")):
        ax[k].set_title(t); ax[k].set_xlabel("iteration")
    ax[2].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(Path(a.out) / "curves.png", dpi=150)
except ImportError:
    print("matplotlib not available; wrote curves.csv only")
print(len(rows), "rows")
