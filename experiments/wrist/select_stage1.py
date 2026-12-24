"""Pick stage 1 runs for stage 2 from the VALIDATION split only (no test data involved).

Candidates: finished runs stage 2 can load: HuBERT only, or HuBERT + CQT (through posi_cqt.py).
The CQT runs are scored on the same validation clips (all have audio, so the clip sets match). Every candidate is predicted
on the first 240 frames of each validation clip exactly as stage 2 calls it (batch size 1, so with
Piano2Posi's attention mask). Per config (seeds averaged):
  err      = mean over hands of the frame-weighted wrist XY error (cm)
  realism  = mean over hands and axes of |log(SD ratio)|  (0 = as much movement as the video)
Pick A (accuracy) = lowest err.
Pick B (movement) = lowest realism among configs with err <= 1.15 x the lowest err (frame-wise error favours still hands), other than A.
The seed-0 run of each picked config is written to <out>/pick_A.txt and pick_B.txt.

python select_stage1.py --cache $OUT/cache --runs $OUT/runs --out $OUT/s2
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import build_model  # noqa: E402
from train_wrist import Split, predict, summarise  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True)
ap.add_argument("--runs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tol", type=float, default=1.15)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
splits = {}

rows = []
for ck in sorted(Path(a.runs).glob("*/last.pt")):
    run = ck.parent.name
    if not (ck.parent / "pred_test.npz").exists():
        continue
    m = torch.load(ck, map_location="cpu", weights_only=False)
    cfg = m["cfg"]
    if cfg.get("extra") not in (None, "cqt") or cfg.get("no_audio") or cfg.get("iters", 1) == 0:
        continue
    ex = cfg.get("extra")
    if ex not in splits:
        splits[ex] = Split(a.cache, "valid", ex)
    va = splits[ex]
    model = build_model(cfg).to(dev)
    model.load_state_dict(m["state_dict"])
    s = summarise(predict(model, va, dev, mask=None, bs=1), va)
    err = np.mean([s[h]["xy_cm"] for h in s])
    real = np.mean([abs(np.log(np.clip(s[h][k], 1e-3, 1e3))) for h in s for k in ("std_x_ratio", "std_y_ratio")])
    rows.append(dict(run=run, config=re.sub(r"_s\d+$", "", run), err=float(err), realism=float(real),
                     sd_x_right=s["right"]["std_x_ratio"], sd_x_left=s["left"]["std_x_ratio"]))
    print(json.dumps(rows[-1]), flush=True)

by = defaultdict(list)
for r in rows:
    by[r["config"]].append(r)
cfgs = {c: dict(err=np.mean([r["err"] for r in v]), realism=np.mean([r["realism"] for r in v]),
                runs=sorted(r["run"] for r in v)) for c, v in by.items()}
A = min(cfgs, key=lambda c: cfgs[c]["err"])
best = cfgs[A]["err"]
ok = [c for c in cfgs if c != A and cfgs[c]["err"] <= a.tol * best]
B = min(ok, key=lambda c: cfgs[c]["realism"]) if ok else None
seed0 = lambda c: next((r for r in cfgs[c]["runs"] if r.endswith("_s0")), cfgs[c]["runs"][0])
(out / "pick_A.txt").write_text(seed0(A) + "\n")
if B:
    (out / "pick_B.txt").write_text(seed0(B) + "\n")
json.dump({"rule": __doc__, "configs": cfgs, "runs": rows, "A": A, "B": B}, open(out / "selection.json", "w"),
          indent=1, default=float)
print("A (accuracy):", A, cfgs[A])
print("B (movement):", B, cfgs.get(B))
