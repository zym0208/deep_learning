"""Does the batch-1 mask change anything in OUR PianoMotion10M copy? Run from $VSC_SCRATCH/PianoMotion10M:
    python $REPO/model2/seeds/verify_mask.py
Prints (1) the source of Unet1D.set_xcond and Piano2Posi's mask lines as installed, (2) for the
December HCAA checkpoint and 3 test clips: max |difference| of the denoiser condition x_cond and
of stage 1's wrist guide between batch 1 (mask) and a duplicated batch (no mask), (3) max
|difference| between the mask / nomask prediction folders written by check_mask.slurm."""
import argparse, glob, inspect, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})
import models.denoise_diffusion as dd
import models.piano2posi as pp
from two_stream_unet import make_unet
from datasets.PianoPose import PianoPose

print("=== Unet1D.set_xcond as installed ===")
print(inspect.getsource(dd.Unet1D.set_xcond))
src = inspect.getsource(pp.Piano2Posi.forward)
print("=== Piano2Posi.forward mask lines ===")
print("\n".join(l for l in src.splitlines() if "mask" in l))

S = os.environ["VSC_SCRATCH"]
L = f"{S}/m2_logs/m2_hcaa"
args = argparse.Namespace(**json.load(open(L + "/args.txt")))
args.preload, args.data_root, args.up_list, args.is_random = False, "/scratch/leuven/395/vsc39592/pianomotion_8020", [], False
ap = argparse.Namespace(**json.load(open(L + "/args_posi.txt"))); ap.hidden_type = getattr(args, "hidden_type", "audio_f")
posi = pp.Piano2Posi(ap)
U = make_unet("cross")
unet = U(dim=args.unet_dim, dim_mults=(1, 2, 4, 8), channels=args.bs_dim, remap_noise=getattr(args, "remap_noise", True),
         condition=True, guide=args.xyz_guide, guide_dim=6, condition_dim=768,
         encoder_type=args.encoder_type, num_layer=args.num_layer)
model = dd.GaussianDiffusion1D_piano2pose(unet, posi, seq_length=240, timesteps=args.timesteps, objective="pred_v")
ck = glob.glob(L + "/piano2pose-iter=14000-*.ckpt")[0]
model.load_state_dict(torch.load(ck, map_location="cpu")["state_dict"])
dev = "cuda" if torch.cuda.is_available() else "cpu"
model.to(dev).eval()
ds = PianoPose(args=args, phase="test")
idx = {seq: i for i, (_, _, seq) in enumerate(ds.file_list)}
items = json.load(open("/scratch/leuven/395/vsc39592/shared_yumin/cache_m2_hcaa/splits.json"))["test"][:3]
with torch.no_grad():
    for it in items:
        b, _ = ds.__getitem__(idx[it["clip"]], True)
        a = torch.as_tensor(b["audio"]); a = (a[:240] if a.ndim == 2 else a[:8 * 16000]).to(dev)[None]
        g1, c1 = model.piano2posi(a, 240, return_hidden=True)
        g2, c2 = model.piano2posi(a.repeat(2, *[1] * (a.ndim - 1)), 240, return_hidden=True)
        c = c1.permute(0, 2, 1)
        unet.set_xcond(c); x1 = unet.x_cond.clone()
        unet.set_xcond(c.repeat(2, 1, 1)); x2 = unet.x_cond[:1].clone()
        print(it["clip"], "x_cond", tuple(c.shape), "max|mask-nomask| =", float((x1 - x2).abs().max()),
              "| x_cond scale", float(x2.abs().mean()),
              "| stage-1 guide max diff", float((g1 - g2[:1]).abs().max()), "cond diff", float((c1 - c2[:1]).abs().max()))
P = f"{S}/m2_seed_preds"
for v in ("cross_it14000", "self_it8000"):
    d = [float(np.abs(np.load(f"{P}/dec_{v}_batched_mask/{it['clip']}_s2c.npz")["right_pose"]
                       - np.load(f"{P}/dec_{v}_batched_nomask/{it['clip']}_s2c.npz")["right_pose"]).max()) for it in items]
    print(v, "prediction folders mask vs nomask, max |right_pose diff| per clip:", d)
