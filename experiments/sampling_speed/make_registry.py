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
ap.add_argument("--reference", default=os.path.join(os.environ.get("VSC_SCRATCH", "."), "m2_seed_preds",
                                                    "dec_cross_it14000_batched_nomask"),
                help="finished 1000-step predictions of the same HCAA checkpoint, used as the official reference "
                     "when the speed root has no official run (timing from timing/hcaa_official_official_1000_s0__*.json)")
a = ap.parse_args()
reg = json.loads(Path(a.base).read_text())
MODEL = {"hcaa": "Model 2 + HCAA (Dec ckpt, no mask)", "self": "Model 2 + Self (Dec ckpt, no mask)",
         "s2c": "S2C pretrained"}
REFS = {"hcaa": "dec_cross_it14000_batched_nomask", "self": "dec_self_it8000_batched_nomask",
        "s2c": "/scratch/leuven/395/vsc39592/shared_yumin/cache_8020"}   # S2C: December per-clip 1000-step run, seed 0


def timing_of(tag, tm):
    """Seconds per clip: from the run itself (run_fast.py), else from fast_batched.py timing files (GPU first)."""
    if tm.get("median_sample_s") is not None:
        return tm
    for dv in ("gpu", "cpu"):
        f = Path(a.root) / "timing" / f"{tag}__{dv}.json"
        if f.exists():
            return {**tm, **{k: v for k, v in json.loads(f.read_text()).items() if k != "clips"}}
    return tm


new = []
for t in sorted(Path(a.root).glob("*/timing.json")):
    d = t.parent
    n = len(list(d.glob("*_s2c.npz")))
    if n < 197:
        print("incomplete", d.name, n)
        continue
    tm = timing_of(d.name, json.loads(t.read_text()))
    fam = d.name.split("_")[0]
    s = tm["steps"]
    cfg = f"{MODEL[fam]} @ {tm['sampler']}-{tm['spacing']}-{s}" + (f"-{tm['amp']}" if tm["amp"] != "none" else "")
    new.append({"name": f"{cfg} seed {tm['sample_seed']}", "config": cfg, "dir": str(d),
                "run": 0, "sample_seed": tm["sample_seed"], "model": MODEL[fam], "sampler": tm["sampler"],
                "spacing": tm["spacing"], "steps": s, "amp": tm["amp"],
                "sec_per_clip": tm.get("median_sample_s"), "loop_sec_per_clip": tm.get("median_loop_s"),
                "gpu": tm.get("gpu")})
for fam, folder in REFS.items():
    ref = Path(a.reference) if fam == "hcaa" else Path(folder) if folder.startswith("/") else Path(a.reference).parent / folder
    if any(m["sampler"] == "official" and m["model"] == MODEL[fam] for m in new) or not ref.is_dir() \
            or len(list(ref.glob("*_s2c.npz"))) < 197:
        continue
    if not any(m["model"] == MODEL[fam] for m in new):        # no sampling runs for this model
        continue
    tm = timing_of(f"{fam}_official_official_1000_s0", {})
    t1 = Path(a.root) / f"{fam}_official_official_1000_s1" / "timing.json"   # S2C: timing-only run on a few clips
    if not tm and t1.exists():
        tm = json.loads(t1.read_text())
    cfg = f"{MODEL[fam]} @ official-official-1000"
    new.append({"name": f"{cfg} " + ("(December per-clip run)" if fam == "s2c" else "(batched run)"), "config": cfg, "dir": str(ref), "run": 0, "sample_seed": 0,
                "model": MODEL[fam], "sampler": "official", "spacing": "official", "steps": 1000, "amp": "none",
                "sec_per_clip": tm.get("median_sample_s"), "loop_sec_per_clip": tm.get("median_loop_s"),
                "gpu": tm.get("gpu")})
names = {m["name"] for m in reg["models"]}
reg["models"] += [m for m in new if m["name"] not in names]
Path(a.out).write_text(json.dumps(reg, indent=1, ensure_ascii=False))
print(len(new), "sampling runs ->", a.out)
for m in new:
    sec = f"{m['sec_per_clip']:.2f} s/clip" if m["sec_per_clip"] is not None else "no timing yet"
    print(f"  {m['config']:60s} seed {m['sample_seed']}  {sec}  ({m['gpu']})")
