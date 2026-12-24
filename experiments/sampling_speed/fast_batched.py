"""Sampling-speed study without waiting for a GPU: quality runs batched (CPU is fine), timing on a few clips.

Stage 1 (piano2posi: wrist guide + audio condition) runs once per clip at batch 1, exactly as in
the December predictions; its outputs are kept in memory and shared by every sampler setting, so
a setting only costs its denoiser calls. Stage 2 then runs per setting:

  --mode quality   all clips, B at a time (no batch-1 mask, as in training), writes
                   OUTROOT/<tag>/<clip>_s2c.npz + _gt.npz (same format as predict_batched.py)
  --mode timing    the first --timing_clips clips at batch 1 (the live-demo case), whole
                   stage 1 + stage 2 time per clip, synchronised; writes OUTROOT/timing/<tag>__<device>.json

Initial noise: x_T of clip k is drawn on the CPU from a generator seeded with
1_000_003 * sample_seed + k, so it is the same for every sampler, batch size and device.
"official" = 1000 ancestral DDPM steps on the official grid, which is the same computation as
p_sample_loop (tests/test_sampling_speed.py::test_ddpm_full_matches_official).

Run from the PianoMotion10M folder through run_variant.py (swaps in the U-Net variant):
    python $REPO/model2/run_variant.py --variant cross --no_singleton_mask \
        $REPO/experiments/sampling_speed/fast_batched.py --exp_path $EXP --ckpt 'piano2pose-iter=14000-*.ckpt' \
        --data_root $DATA --grid grid_hcaa.txt --tasks 2,3 --mode quality --outroot $VSC_SCRATCH/speed
"""
import argparse
import glob
import json
import os
import platform
import statistics as st
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import samplers as S  # noqa: E402

_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})

from datasets.PianoPose import PianoPose  # noqa: E402
from models.piano2posi import Piano2Posi  # noqa: E402
import models.denoise_diffusion as dd  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--exp_path", required=True)
p.add_argument("--ckpt", required=True, help="file name or glob inside --exp_path")
p.add_argument("--data_root", required=True)
p.add_argument("--mode", choices=["quality", "timing"], default="quality")
p.add_argument("--grid", default=os.path.join(HERE, "grid_hcaa.txt"))
p.add_argument("--tasks", default="2,3", help="grid task ids to run (comma-separated)")
p.add_argument("--outroot", required=True)
p.add_argument("--prefix", default="hcaa")
p.add_argument("--clips_from", default="/scratch/leuven/395/vsc39592/shared_yumin/cache_m2_hcaa/splits.json")
p.add_argument("--batch", type=int, default=40)
p.add_argument("--timing_clips", type=int, default=6, help="timing mode: clips per setting (first is warm-up)")
p.add_argument("--limit", type=int, default=0)
p.add_argument("--device", default="auto")
p.add_argument("--threads", type=int, default=0)
p.add_argument("--amp_only", action="store_true", help="only the mixed-precision grid lines (GPU quality runs)")
a = p.parse_args()

dev = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else
                   ("cpu" if a.device == "auto" else a.device))
if a.threads:
    torch.set_num_threads(a.threads)
devname = torch.cuda.get_device_name(dev) if dev.type == "cuda" else f"CPU ({platform.processor() or platform.machine()}, {torch.get_num_threads()} threads)"
devtag = "gpu" if dev.type == "cuda" else "cpu"


def sync():
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


# ---------------------------------------------------------------- model (as predict_batched.py)
args = argparse.Namespace(**json.load(open(a.exp_path + "/args.txt")))
args.preload, args.data_root, args.up_list, args.is_random = False, a.data_root, [], False
ds = PianoPose(args=args, phase="test")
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
ck = sorted(glob.glob(os.path.join(a.exp_path, a.ckpt)))
assert ck, f"no checkpoint {a.ckpt} in {a.exp_path}"
state = torch.load(ck[0], map_location="cpu")
model.load_state_dict(state["state_dict"])
model.to(dev).eval()
print("loaded", os.path.basename(ck[0]), "unet", type(unet).__name__, "on", devname, flush=True)

items = json.load(open(a.clips_from))["test"]
if a.limit:
    items = items[:a.limit]
if a.mode == "timing":
    items = items[:a.timing_clips]
n = args.train_sec * 30
half = args.bs_dim // 2
scale = torch.tensor([1.5, 1.5, 25.0])
sched = S.Schedule(model.alphas_cumprod)

grid = []
tasks = {int(t) for t in a.tasks.split(",")}
for line in open(a.grid):
    f = line.split()
    if not f or f[0].startswith("#") or int(f[0]) not in tasks:
        continue
    _, sampler, steps, spacing, seed, amp = f[:6]
    if a.amp_only and amp == "none":
        continue
    if amp != "none" and dev.type != "cuda":
        print("skip (mixed precision needs a GPU):", line.strip())
        continue
    grid.append(dict(sampler=sampler, steps=int(steps), spacing=spacing, seed=int(seed), amp=amp))


def tag_of(g):
    t = f"{a.prefix}_{g['sampler']}_{g['spacing']}_{g['steps']}_s{g['seed']}"
    return t + (f"_{g['amp']}" if g["amp"] != "none" else "")


def x_T(seed, ks):
    out = []
    for k in ks:
        gen = torch.Generator().manual_seed(1_000_003 * seed + k)
        out.append(torch.randn((1, model.channels, n), generator=gen))
    return torch.cat(out).to(dev)


def autocast(amp):
    import contextlib
    if amp == "none":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if amp == "bf16" else torch.float16)


def stage1(it):
    batch, _ = ds.__getitem__(index[it["clip"]], True)
    audio = torch.as_tensor(batch["audio"])
    audio = audio[:n] if audio.ndim == 2 else audio[:args.train_sec * 16000]
    g, c = model.piano2posi(audio.to(dev).unsqueeze(0), n, return_hidden=True)
    return g.permute(0, 2, 1), c.permute(0, 2, 1), batch


def stage2(g, cond, guide, x):
    """One sampler setting on a batch; returns (poses, number of network calls)."""
    model.model.set_xcond(cond)
    b, nfe = x.shape[0], [0]

    def denoise(xt, t):
        nfe[0] += 1
        tt = torch.full((b,), t, device=dev, dtype=torch.long)
        with autocast(g["amp"]):
            out = model.model_predictions(xt, tt, None, cond, guide, clip_x_start=True)
        return out.pred_x_start.float()
    sampler, steps = ("ddpm", sched.T) if g["sampler"] == "official" else (g["sampler"], g["steps"])
    gen = torch.Generator(device=dev).manual_seed(1_000_003 * g["seed"] + 7919)
    return S.run(sampler, denoise, sched, x, steps, gen, spacing=g["spacing"]), nfe[0]


f32 = lambda x: x.float().cpu().numpy()
os.makedirs(a.outroot, exist_ok=True)
with torch.no_grad():
    if a.mode == "timing":
        os.makedirs(os.path.join(a.outroot, "timing"), exist_ok=True)
        for g in grid:
            rows = []
            for k, it in enumerate(items):
                sync(); t0 = time.perf_counter()
                guide, cond, _ = stage1(it)
                sync(); t1 = time.perf_counter()
                _, nfe = stage2(g, cond, guide, x_T(g["seed"], [k]))
                sync(); t2 = time.perf_counter()
                rows.append(dict(clip=it["clip"], stage1_s=t1 - t0, loop_s=t2 - t1, sample_s=t2 - t0, nfe=nfe))
            warm = rows[1:] or rows
            rec = dict(sampler=g["sampler"], steps=sched.T if g["sampler"] == "official" else g["steps"],
                       spacing=g["spacing"], sample_seed=g["seed"], amp=g["amp"], device=devname, gpu=devname,
                       batch=1, clips=rows, median_sample_s=st.median(r["sample_s"] for r in warm),
                       median_loop_s=st.median(r["loop_s"] for r in warm),
                       median_stage1_s=st.median(r["stage1_s"] for r in warm),
                       mean_nfe=sum(r["nfe"] for r in warm) / len(warm), torch=torch.__version__,
                       checkpoint=os.path.basename(ck[0]), note="first clip is warm-up and excluded from medians")
            path = os.path.join(a.outroot, "timing", f"{tag_of(g)}__{devtag}.json")
            json.dump(rec, open(path, "w"), indent=1)
            print(f"timing {tag_of(g):40s} {rec['median_sample_s']:8.3f} s/clip (loop {rec['median_loop_s']:.3f}, "
                  f"stage 1 {rec['median_stage1_s']:.3f}, nfe {rec['mean_nfe']:.0f}) on {devname}", flush=True)
    else:
        t0 = time.time()
        S1 = [stage1(it) for it in items]
        print(f"stage 1 for {len(items)} clips in {time.time() - t0:.0f}s", flush=True)
        for g in grid:
            out = os.path.join(a.outroot, tag_of(g))
            if os.path.exists(os.path.join(out, "timing.json")) and \
                    len(glob.glob(os.path.join(out, "*_s2c.npz"))) >= len(items):
                print("done already:", tag_of(g)); continue
            os.makedirs(out, exist_ok=True)
            t0, nfes = time.time(), []
            for bi in range(0, len(items), a.batch):
                ks = list(range(bi, min(bi + a.batch, len(items))))
                guide = torch.cat([S1[k][0] for k in ks]); cond = torch.cat([S1[k][1] for k in ks])
                pose_hat, nfe = stage2(g, cond, guide, x_T(g["seed"], ks))
                nfes.append(nfe)
                for j, k in enumerate(ks):
                    clip, batch = items[k]["clip"], S1[k][2]
                    pose, gd = pose_hat[j].permute(1, 0), guide[j].permute(1, 0).cpu()
                    rp = torch.as_tensor(batch["right"])[:n]; lp = torch.as_tensor(batch["left"])[:n]
                    np.savez(f"{out}/{clip}_s2c.npz", right_pose=f32(pose[:, :half] * np.pi),
                             left_pose=f32(pose[:, half:] * np.pi), right_trans=f32(gd[:, :3] * scale),
                             left_trans=f32(gd[:, 3:] * scale), fps=30)
                    np.savez(f"{out}/{clip}_gt.npz", right_pose=f32(rp[:, 4:]), left_pose=f32(lp[:, 4:]),
                             right_trans=f32(rp[:, 1:4]), left_trans=f32(lp[:, 1:4]),
                             valid_right=f32(rp[:, 0]), valid_left=f32(lp[:, 0]), fps=30)
            # timing.json marks the run complete; seconds per clip come from the timing runs
            # (make_registry.py reads OUTROOT/timing/<tag>__gpu.json, else __cpu.json)
            json.dump(dict(sampler=g["sampler"], steps=sched.T if g["sampler"] == "official" else g["steps"],
                           spacing=g["spacing"], sample_seed=g["seed"], amp=g["amp"], mode="quality",
                           batch=a.batch, device=devname, wall_s=time.time() - t0, mean_nfe=float(np.mean(nfes)),
                           checkpoint=os.path.basename(ck[0])), open(os.path.join(out, "timing.json"), "w"), indent=1)
            json.dump({"test": items}, open(os.path.join(out, "splits.json"), "w"))
            print(f"quality {tag_of(g):40s} {len(items)} clips in {time.time() - t0:.0f}s on {devname}", flush=True)
print("finished", a.mode, flush=True)
