"""Batched test-set prediction for Model 2 variants: same output as cache_predictions_m2.py, ~20x faster.

cache_predictions_m2.py samples one clip at a time (1000 diffusion steps x 197 clips, about an
hour on an H100). Here:
  * stage 1 (piano2posi: wrist guide + audio condition) still runs ONE clip at a time, exactly as
    in the December predictions (its transformer applies the batch-1 mask; changing that would
    change the wrist trajectories, which belongs to the stage-1 study, not to this ablation);
  * stage 2 (the diffusion sampler) runs B clips at once, which is also how it was trained
    (no batch-1 mask in the denoiser's condition transformer, cf. run_variant --no_singleton_mask).
  * sampling noise: torch.manual_seed(sample_seed * 1000 + batch index) before each batch, the
    same noise for every variant (all variants sample tensors of shape (B, 96, 240)).
The clip list and order are taken from --clips_from (default: shared_yumin/cache_m2_hcaa), so
every run is scored on the same 197 clips as the December caches.

Run from the PianoMotion10M folder through run_variant.py (which swaps in the U-Net variant):
    python $REPO/model2/run_variant.py --variant gated $REPO/model2/predict_batched.py \
        --exp_path $LOGDIR/gated_s1 --ckpt final_state.pt --out $OUT --data_root $DATA
"""
import argparse
import json
import os
import time

import numpy as np
import torch

_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})

from datasets.PianoPose import PianoPose  # noqa: E402
from models.piano2posi import Piano2Posi  # noqa: E402
import models.denoise_diffusion as dd  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--exp_path", required=True)
p.add_argument("--ckpt", default="final_state.pt")
p.add_argument("--data_root", required=True)
p.add_argument("--mode", default="test")
p.add_argument("--out", required=True)
p.add_argument("--clips_from", default="/scratch/leuven/395/vsc39592/shared_yumin/cache_m2_hcaa/splits.json")
p.add_argument("--batch", type=int, default=40)
p.add_argument("--sample_seed", type=int, default=0)
p.add_argument("--limit", type=int, default=0, help="only the first N clips (for a quick check)")
p.add_argument("--singleton_mask", action="store_true",
               help="apply the denoiser's batch-1 mask to every clip (as the per-clip December predictions "
                    "did), with the same sampling noise as without it: isolates the effect of the mask")
a = p.parse_args()

args = argparse.Namespace(**json.load(open(a.exp_path + "/args.txt")))
args.preload, args.data_root, args.up_list, args.is_random = False, a.data_root, [], False
ds = PianoPose(args=args, phase=a.mode)
index = {seq: i for i, (_, _, seq) in enumerate(ds.file_list)}

ap = argparse.Namespace(**json.load(open(a.exp_path + "/args_posi.txt")))
ht = getattr(args, "hidden_type", "audio_f")
ap.hidden_type = ht
piano2posi = Piano2Posi(ap)
wav = 768 if "base" in ap.wav2vec_path else 1024
cond_dim = {"audio_f": wav, "hidden_f": getattr(ap, "feature_dim", 0),
            "both": getattr(ap, "feature_dim", 0) + wav}.get(ht, wav)
unet = dd.Unet1D(dim=args.unet_dim, dim_mults=(1, 2, 4, 8), channels=args.bs_dim,
                 remap_noise=getattr(args, "remap_noise", True), condition=True,
                 guide=args.xyz_guide, guide_dim=6 if args.xyz_guide else 0, condition_dim=cond_dim,
                 encoder_type=getattr(args, "encoder_type", "none"), num_layer=getattr(args, "num_layer", None))
model = dd.GaussianDiffusion1D_piano2pose(unet, piano2posi, seq_length=args.train_sec * 30,
                                          timesteps=args.timesteps, objective="pred_v")
state = torch.load(os.path.join(a.exp_path, a.ckpt), map_location="cpu")
model.load_state_dict(state["state_dict"])
print("loaded", a.ckpt, "iteration", state.get("iteration"), "unet", type(unet).__name__, flush=True)
model.to("cuda").eval()
if a.singleton_mask:
    _set = unet.set_xcond

    def set_xcond_masked(x_cond):          # each clip through the condition transformer alone
        parts = []
        for i in range(x_cond.shape[0]):
            _set(x_cond[i:i + 1])
            parts.append(unet.x_cond)
        unet.x_cond = torch.cat(parts)
    unet.set_xcond = set_xcond_masked

items = json.load(open(a.clips_from))["test"]
if a.limit:
    items = items[:a.limit]
n = args.train_sec * 30
scale = torch.tensor([1.5, 1.5, 25]).cuda()
half = args.bs_dim // 2
os.makedirs(a.out, exist_ok=True)
f = lambda x: x.float().cpu().numpy()

with torch.no_grad():
    for bi in range(0, len(items), a.batch):
        t0 = time.time()
        chunk = items[bi:bi + a.batch]
        guides, conds, gts = [], [], []
        for it in chunk:
            batch, _ = ds.__getitem__(index[it["clip"]], True)
            audio = torch.as_tensor(batch["audio"])
            # first train_sec seconds, as cache_predictions_m2.py: cached HuBERT features are
            # (frames, dim) at 30 fps for the whole clip; raw audio is a 16 kHz waveform
            audio = audio[:n] if audio.ndim == 2 else audio[:args.train_sec * 16000]
            audio = audio.cuda().unsqueeze(0)
            rp = torch.as_tensor(batch["right"])[:n]
            lp = torch.as_tensor(batch["left"])[:n]
            assert rp.shape[0] == n, (it["clip"], rp.shape)
            g, c = model.piano2posi(audio, n, return_hidden=True)      # batch 1, as in December
            assert g.shape[1] == n and c.shape[1] == n, (it["clip"], tuple(audio.shape), g.shape, c.shape)
            guides.append(g.permute(0, 2, 1)); conds.append(c.permute(0, 2, 1)); gts.append((rp, lp))
        guide, cond = torch.cat(guides), torch.cat(conds)
        torch.manual_seed(a.sample_seed * 1000 + bi // a.batch)
        sample_fn = model.p_sample_loop if not model.is_ddim_sampling else model.ddim_sample
        pose_hat = sample_fn((len(chunk), model.channels, n), cond, guide)
        for k, it in enumerate(chunk):
            pose, gd = pose_hat[k].permute(1, 0), guide[k].permute(1, 0)
            rp, lp = gts[k]
            np.savez(f"{a.out}/{it['clip']}_s2c.npz", right_pose=f(pose[:, :half] * np.pi),
                     left_pose=f(pose[:, half:] * np.pi), right_trans=f(gd[:, :3] * scale),
                     left_trans=f(gd[:, 3:] * scale), fps=30)
            np.savez(f"{a.out}/{it['clip']}_gt.npz", right_pose=f(rp[:, 4:]), left_pose=f(lp[:, 4:]),
                     right_trans=f(rp[:, 1:4]), left_trans=f(lp[:, 1:4]),
                     valid_right=f(rp[:, 0]), valid_left=f(lp[:, 0]), fps=30)
        print(f"[{bi + len(chunk)}/{len(items)}] batch done in {time.time() - t0:.0f}s", flush=True)

json.dump({"test": items, "note": f"{a.exp_path} {a.ckpt} iteration {state.get('iteration')}, "
           f"batched sampling (batch {a.batch}, seed {a.sample_seed}), stage 1 per clip, "
           f"denoiser batch-1 mask {'on' if a.singleton_mask else 'off'}"},
          open(f"{a.out}/splits.json", "w"), indent=1)
print("saved", len(items), "clips to", a.out)
