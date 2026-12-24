"""Registry fragment for the shared evaluation ($VSC_SCRATCH/ueval/registry.d/wrist.json) from
the finished wrist runs, plus wrist-only variants.

Entries:
  Model 2 + new stage 1 (pick A|B)          stage 2 retrained on the picked stage 1 (s2.slurm)
  Model 2 + video wrist (oracle guide)      stage 2 of pick A sampled with the video's wrist track
  Model 2 poses + new wrist (pick A|B)      Model 2's December poses (cache_m2) with the picked
                                            run's stage 1 wrist track (no retraining; wrist only)
python fragment.py --out_root $OUT --s $S --frag $VSC_SCRATCH/ueval/registry.d/wrist.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out_root", required=True)
ap.add_argument("--s", required=True, help="shared_yumin")
ap.add_argument("--frag", required=True)
ap.add_argument("--wristonly", nargs="*", default=["c07_lr_velmask_cqt_s0", "c08_lr_velmask_amp1_cqt_s0"],
                help="extra stage 1 runs (e.g. with the CQT input, which Piano2Posi cannot load) paired "
                     "with the December Model 2 poses")
a = ap.parse_args()
O, S = Path(a.out_root), Path(a.s)
items = [x["clip"] for x in json.load(open(S / "cache_m2_hcaa" / "splits.json"))["test"]]
models, comps = [], []


def complete(d):
    return all((Path(d) / f"{c}_s2c.npz").exists() for c in items)


picks = [(p, (O / "s2" / f"pick_{p}.txt").read_text().strip()) for p in ("A", "B")
         if (O / "s2" / f"pick_{p}.txt").exists()]
picks += [(r, r) for r in a.wristonly if r not in {run for _, run in picks}]
for pick, run in picks:
    label = f"pick {pick}" if pick in ("A", "B") else run
    pred = O / "s2" / f"pred_{run}"
    name = f"Model 2 + new stage 1 ({label})"
    if pick in ("A", "B") and complete(pred):
        models.append({"name": name, "config": name, "dir": str(pred), "run": 0, "stage1_run": run})
        comps.append([name, "Model 2"])
    # wrist only: December Model 2 poses + this run's stage 1 track (as stage 2 would receive it)
    pf = O / "runs" / run / "pred_test197.npz"
    if not pf.exists():
        print("no", pf, "- skipping the wrist-only entry"); continue
    z = np.load(pf)
    P = dict(zip([str(c) for c in z["clips"]], z["deployed"]))
    d = O / "s2" / f"wristonly_{run}"
    d.mkdir(parents=True, exist_ok=True)
    for c in items:
        m = np.load(S / "cache_m2" / f"{c}_s2c.npz")
        p = P.get(c)
        if p is None:
            break
        np.savez(d / f"{c}_s2c.npz", right_pose=m["right_pose"], left_pose=m["left_pose"],
                 right_trans=p[:, :3].astype(np.float32), left_trans=p[:, 3:].astype(np.float32), fps=30)
    if complete(d):
        n2 = f"Model 2 poses + new wrist ({label})"
        models.append({"name": n2, "config": n2, "dir": str(d), "run": 0, "stage1_run": run})
        comps.append([n2, "Model 2"])
orc = O / "s2" / "pred_oracle_A"
if complete(orc):
    n3 = "Model 2 + video wrist (oracle guide)"
    models.append({"name": n3, "config": n3, "dir": str(orc), "run": 0})
    comps.append([n3, "Model 2"])
Path(a.frag).parent.mkdir(parents=True, exist_ok=True)
json.dump({"models": models, "comparisons": comps}, open(a.frag, "w"), indent=1)
print(json.dumps({"models": models, "comparisons": comps}, indent=1))
