"""Does any Model 2 path couple clips that share a batch? Run from $VSC_SCRATCH/PianoMotion10M:
    python $REPO/model2/seeds/verify_batch_coupling.py
Empirical test, independent of reading the code: for test clips A and B, compare the outputs for A
in the batch [A, A] with those for A in the batch [A, B]. Both batches have size 2, so the batch-1
mask plays no role. Any difference means A's result depends on its batch companion.
Checks (1) stage 1 piano2posi (wrist guide and the condition features) as used in stage-2
training, (2) the denoiser U-Net of each variant (one forward pass at a fixed t and noise), and
prints the installed Piano2Posi.forward and the PianoPose lines that load the audio."""
import argparse, glob, inspect, json, os, sys
import torch
sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{**k, "weights_only": False})
import models.denoise_diffusion as dd
import models.piano2posi as pp
from datasets.PianoPose import PianoPose
from two_stream_unet import make_unet

print("=== Piano2Posi.forward (installed) ===")
print("\n".join(inspect.getsource(pp.Piano2Posi.forward).splitlines()[:30]))
print("=== PianoPose lines mentioning feat/audio/processor ===")
for i, l in enumerate(inspect.getsource(sys.modules[PianoPose.__module__]).splitlines()):
    if any(k in l for k in ("feat_root", "np.load", "processor", "librosa", "normal")):
        print(i, l)

S = os.environ["VSC_SCRATCH"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
items = json.load(open("/scratch/leuven/395/vsc39592/shared_yumin/cache_m2_hcaa/splits.json"))["test"]
for name, run, variant in (("HCAA Dec", "m2_hcaa", "cross"), ("Self Dec", "m2_selfattn", "self")):
    L = f"{S}/m2_logs/{run}"
    args = argparse.Namespace(**json.load(open(L + "/args.txt")))
    args.preload, args.data_root, args.up_list, args.is_random = False, "/scratch/leuven/395/vsc39592/pianomotion_8020", [], False
    ap = argparse.Namespace(**json.load(open(L + "/args_posi.txt"))); ap.hidden_type = getattr(args, "hidden_type", "audio_f")
    unet = make_unet(variant)(dim=args.unet_dim, dim_mults=(1, 2, 4, 8), channels=args.bs_dim, remap_noise=True,
                              condition=True, guide=True, guide_dim=6, condition_dim=768,
                              encoder_type=args.encoder_type, num_layer=args.num_layer)
    model = dd.GaussianDiffusion1D_piano2pose(unet, pp.Piano2Posi(ap), seq_length=240, timesteps=args.timesteps, objective="pred_v")
    model.load_state_dict(torch.load(sorted(glob.glob(L + "/piano2pose-iter=*.ckpt"))[-1], map_location="cpu")["state_dict"])
    model.to(dev).eval()
    ds = PianoPose(args=args, phase="test")
    idx = {seq: i for i, (_, _, seq) in enumerate(ds.file_list)}
    def audio(c):
        b, _ = ds.__getitem__(idx[c], True)
        a = torch.as_tensor(b["audio"])
        return (a[:240] if a.ndim == 2 else a[:8 * 16000]).float().to(dev)
    with torch.no_grad():
        for A, B in ((items[0]["clip"], items[1]["clip"]), (items[2]["clip"], items[3]["clip"])):
            a, b = audio(A), audio(B)
            gAA, cAA = model.piano2posi(torch.stack([a, a]), 240, return_hidden=True)
            gAB, cAB = model.piano2posi(torch.stack([a, b]), 240, return_hidden=True)
            print(f"[{name}] stage 1, clip {A}: guide max|[A,A]-[A,B]| = {float((gAA[0]-gAB[0]).abs().max()):.3e}"
                  f" (guide scale {float(gAA[0].abs().mean()):.3e}); cond max diff = {float((cAA[0]-cAB[0]).abs().max()):.3e}")
            torch.manual_seed(0)
            x = torch.randn(1, 96, 240, device=dev); t = torch.full((2,), 500, device=dev, dtype=torch.long)
            cond, guide = cAA.permute(0, 2, 1), gAA.permute(0, 2, 1)
            condB = torch.stack([cAA[0], cAB[1]]).permute(0, 2, 1); guideB = torch.stack([gAA[0], gAB[1]]).permute(0, 2, 1)
            xB = torch.cat([x, torch.randn_like(x)])
            unet.set_xcond(cond); yAA = unet(x.repeat(2, 1, 1), t, None, unet.x_cond, guide)
            unet.set_xcond(condB); yAB = unet(xB, t, None, unet.x_cond, guideB)
            print(f"[{name}] denoiser ({variant}), clip {A}: output max|[A,A]-[A,B]| = {float((yAA[0]-yAB[0]).abs().max()):.3e}"
                  f" (output scale {float(yAA[0].abs().mean()):.3e})")
