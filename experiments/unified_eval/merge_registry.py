"""Merge the base registry with registry fragments dropped into a folder (and, optionally, the
sampling-speed runs), so a queued evaluation job picks up models added after it was submitted.

    python merge_registry.py --base models_wice.json --extra_dir $VSC_SCRATCH/ueval/registry.d \
        [--speed_root $VSC_SCRATCH/speed] --out merged.json
A fragment is any *.json with {"models": [...], "comparisons": [...]} (same fields as the registry).
The same name later wins; the same prediction folder under a second name is skipped (first name kept);\ncomparisons are de-duplicated.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--base", default=str(HERE / "models_wice.json"))
ap.add_argument("--extra_dir", default=None)
ap.add_argument("--speed_root", default=None)
ap.add_argument("--extra_glob", action="append", default=[], help="more fragment files, e.g. '/x/entry_*.json'")
ap.add_argument("--out", required=True)
a = ap.parse_args()
base = a.base
if a.speed_root and Path(a.speed_root).is_dir():
    tmp = a.out + ".speed.json"
    subprocess.run([sys.executable, str(HERE.parent / "sampling_speed" / "make_registry.py"), "--root", a.speed_root,
                    "--base", base, "--out", tmp], check=True)
    base = tmp
reg = json.loads(Path(base).read_text())
models = {m["name"]: m for m in reg["models"]}
comps = [tuple(c) for c in reg.get("comparisons", [])]
import glob
files = sorted(Path(a.extra_dir).glob("*.json")) if a.extra_dir and Path(a.extra_dir).is_dir() else []
for g in a.extra_glob:
    files += [Path(x) for x in sorted(glob.glob(g))]
for f in files:
    try:
        frag = json.loads(f.read_text())
    except json.JSONDecodeError as e:
        print("SKIP unreadable fragment", f, e)
        continue
    if isinstance(frag, list):                          # a bare list of model entries
        frag = {"models": frag}
    elif "name" in frag and "dir" in frag:              # a single model entry
        frag = {"models": [frag]}
    for m in frag.get("models", []):
        key = (str(Path(m["dir"])), m.get("suffix", "_s2c.npz"))
        other = next((n for n, x in models.items() if n != m["name"] and "sampler" not in x and
                      (str(Path(x["dir"])), x.get("suffix", "_s2c.npz")) == key), None)
        # (a sampling-study entry may share its folder with a normal entry: the 1000-step reference)
        if other:                                   # same predictions listed twice: keep the first name
            print(f"  duplicate of {other!r}, skipped: {m['name']!r} ({m['dir']})")
            continue
        models[m["name"]] = m
    comps += [tuple(c) for c in frag.get("comparisons", [])]
    print(f"fragment {f.name}: {len(frag.get('models', []))} models")
reg["models"] = list(models.values())
reg["comparisons"] = [list(c) for c in dict.fromkeys(comps)]
Path(a.out).write_text(json.dumps(reg, indent=1, ensure_ascii=False))
print(len(reg["models"]), "models,", len(reg["comparisons"]), "comparisons ->", a.out)
