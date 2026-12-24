"""Predict the 197 test clips with every finished stage 1 run (last.pt), from a separate test
cache (prep_wrist.py --phases test --out <test cache>). Writes <run>/pred_test197.npz with the
same keys as train_wrist.py's pred_test.npz (clips, deployed, nomask, alibi; metres).

python predict_test.py --test_cache $OUT/cache_test --runs $OUT/runs
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import build_model  # noqa: E402
from train_wrist import Split, predict, summarise  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--test_cache", required=True)
ap.add_argument("--runs", required=True)
ap.add_argument("--name", default="pred_test197.npz")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
splits = {}
for ck in sorted(Path(a.runs).glob("*/last.pt")):
    d = ck.parent
    if (d / a.name).exists():
        continue
    m = torch.load(ck, map_location="cpu", weights_only=False)
    cfg = m["cfg"]
    ex = cfg.get("extra")
    if ex not in splits:
        splits[ex] = Split(a.test_cache, "test", ex)
    te = splits[ex]
    model = build_model(cfg).to(dev)
    model.load_state_dict(m["state_dict"])
    clips = [te.meta["clips"][i][2] for i in te.idx]
    P = {mode: predict(model, te, dev, mask=mask, bs=1)
         for mode, mask in (("deployed", None), ("nomask", "none"), ("alibi", "alibi"))}
    np.savez(d / a.name, clips=np.array(clips), **P)
    s = {k: summarise(v, te) for k, v in P.items()}
    json.dump(s, open(d / a.name.replace(".npz", "_summary.json"), "w"), indent=1)
    print(d.name, len(clips), "clips; right deployed", json.dumps(s["deployed"]["right"]), flush=True)
