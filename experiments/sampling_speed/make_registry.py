"""Turn finished sampling runs ($VSC_SCRATCH/speed/*/timing.json) into unified-evaluation entries.

    python make_registry.py [--root $VSC_SCRATCH/speed] [--base ../unified_eval/models_wice.json] \
        [--out ../unified_eval/models_speed.json]
The output registry = the base registry + one entry per complete run (197 predictions), with
steps, sampler, spacing and the median seconds per clip (whole model.sample call, warm GPU).
"""
import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.join(os.environ.get("VSC_SCRATCH", "."), "speed"))
ap.add_argument("--base", default=str(HERE.parent / "unified_eval" / "models_wice.json"))
ap.add_argument("--out", default=str(HERE.parent / "unified_eval" / "models_speed.json"))
a = ap.parse_args()
reg = json.loads(Path(a.base).read_text())
MODEL = {"hcaa": "Model 2 + HCAA (Dec ckpt, no mask)", "s2c": "S2C pretrained"}
new = []
for t in sorted(Path(a.root).glob("*/timing.json")):
    d = t.parent
    n = len(list(d.glob("*_s2c.npz")))
    if n < 197:
        print("incomplete", d.name, n)
        continue
    tm = json.loads(t.read_text())
    fam = d.name.split("_")[0]
    s = tm["steps"]
    cfg = f"{MODEL[fam]} @ {tm['sampler']}-{tm['spacing']}-{s}" + (f"-{tm['amp']}" if tm["amp"] != "none" else "")
    new.append({"name": f"{cfg} seed {tm['sample_seed']}", "config": cfg, "dir": str(d),
                "run": 0, "sample_seed": tm["sample_seed"], "model": MODEL[fam], "sampler": tm["sampler"],
                "spacing": tm["spacing"], "steps": s, "amp": tm["amp"],
                "sec_per_clip": tm.get("median_sample_s"), "loop_sec_per_clip": tm.get("median_loop_s"),
                "gpu": tm.get("gpu")})
names = {m["name"] for m in reg["models"]}
reg["models"] += [m for m in new if m["name"] not in names]
Path(a.out).write_text(json.dumps(reg, indent=1, ensure_ascii=False))
print(len(new), "sampling runs ->", a.out)
for m in new:
    print(f"  {m['config']:60s} seed {m['sample_seed']}  {m['sec_per_clip']:.2f} s/clip  ({m['gpu']})")
