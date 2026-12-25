"""Overwrite the timing of sampling runs in finished results with a timing table, then rerun report.py.

    python apply_timing.py --results results --timing gpu_timing_a100.csv [--model "Model 2 + HCAA (Dec ckpt, no mask)"]

Used when per-run timing files were lost (e.g. a full disk) but the job log has every number. Matches
models/*/meta.json by the run folder name (= the table's config column); the 1000-step reference that
points at another folder is matched as <family>_official_official_1000_s0 via --model / --family.
"""
import argparse
import csv
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--timing", required=True)
ap.add_argument("--model", default="Model 2 + HCAA (Dec ckpt, no mask)")
ap.add_argument("--family", default="hcaa")
a = ap.parse_args()
with open(a.timing) as f:
    tab = {r["config"]: r for r in csv.DictReader(f) if not r["config"].startswith("#")}
n = 0
for mf in sorted(Path(a.results, "models").glob("*/meta.json")):
    m = json.loads(mf.read_text())
    if not m.get("steps"):
        continue
    tag = Path(m["dir"]).name
    if tag not in tab and m.get("sampler") == "official" and m.get("model") == a.model:
        tag = f"{a.family}_official_official_1000_s0"
    r = tab.get(tag)
    if r is None:
        continue
    old = (m.get("sec_per_clip"), m.get("gpu"))
    m.update(sec_per_clip=float(r["sec_per_clip"]), loop_sec_per_clip=float(r["loop_sec"]), gpu=r["gpu"])
    mf.write_text(json.dumps(m, indent=1, default=float))
    n += 1
    print(f"{m['name']:70s} {old} -> {m['sec_per_clip']:.3f} s ({m['gpu']})")
print(n, "runs updated")
