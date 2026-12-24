"""Write a trained WristNet run as a Piano2Posi stage 1 folder that train_diffusion.py
(--piano2posi_path) and cache_predictions_m2.py can load unchanged.

The original m2f_posi_tf4 checkpoint is used as the template (it also holds the unused HuBERT
weights); every WristNet tensor replaces the one with the same name. Only runs without a pitch
input can be exported (Piano2Posi has no input for it).

python export_posi.py --run $OUT/runs/c05_lr_velmask_amp1_s0 --orig $S/m2f_posi_tf4 --out $OUT/s2/posi_c05
"""
import argparse
import os
import shutil
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--orig", required=True, help="stage 1 folder with args.txt and the template checkpoint")
ap.add_argument("--orig_ckpt", default=None, help="template checkpoint name (default: the one train_diffusion picks)")
ap.add_argument("--out", required=True)
a = ap.parse_args()

mine = torch.load(Path(a.run) / "last.pt", map_location="cpu", weights_only=False)
cfg = mine["cfg"]
assert cfg.get("extra") in (None, "cqt") and not cfg.get("no_audio"), "only HuBERT or HuBERT+CQT runs can be exported"
cqt = cfg.get("extra") == "cqt"   # needs posi_cqt.py at load time and the [HuBERT | CQT] feature folder
ck = a.orig_ckpt or sorted(i for i in os.listdir(a.orig) if ".ckpt" in i)[-1]   # train_diffusion.py's rule
tpl = torch.load(Path(a.orig) / ck, map_location="cpu", weights_only=False)
sd = tpl["state_dict"]
n = 0
for k, v in mine["state_dict"].items():
    if cqt and k.startswith("extra_map."):
        sd[k] = v.clone(); n += 1
        continue
    assert k in sd and sd[k].shape == v.shape, f"{k} not in the template or wrong shape"
    sd[k] = v.clone()
    n += 1
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for old in out.glob("*.ckpt"):
    old.unlink()
shutil.copy(Path(a.orig) / "args.txt", out / "args.txt")
name = f"piano2posi-iter={cfg['iters']}-val_loss=0.0.ckpt"
torch.save({"state_dict": sd, "hyper_parameters": tpl.get("hyper_parameters"),
            "wrist_run": str(a.run), "template": ck}, out / name)
(out / "SOURCE.txt").write_text(f"run {a.run}\ntemplate {a.orig}/{ck}\nreplaced {n} tensors\n"
                                f"input {'hubert+cqt (posi_cqt.py)' if cqt else 'hubert'}\n")
if cqt:
    (out / "CQT").write_text("this stage 1 needs posi_cqt.py and the [HuBERT | CQT] feature folder\n")
print(f"replaced {n} tensors from {a.run} in {ck} -> {out / name}")
