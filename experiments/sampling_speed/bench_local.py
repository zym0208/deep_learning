"""Denoising time on a local GPU (e.g. the RTX 3060 laptop of the live demo) for each sampler.

Times only the pose-diffusion part of one 8-s window (240 frames), the part that made the live demo
slow. The network is built from the HCAA run's args.txt; weights are random unless --ckpt is
given (the time does not depend on the weights). Stage 1 (HuBERT + wrist) and note transcription
are not included; their time is in timing.json of the cluster runs and in the demo log.

    python bench_local.py --pm10m D:/path/PianoMotion10M --args D:/path/m2_hcaa/args.txt [--ckpt ...] \
        [--variant cross] [--repeats 3] [--out bench_rtx3060.json]
"""
import argparse
import json
import os
import statistics
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
GRID = [("official", 1000, "official"), ("ddpm", 250, "official"), ("ddim", 100, "official"),
        ("ddim", 50, "official"), ("ddim", 25, "official"), ("dpmpp2m", 50, "logsnr"),
        ("dpmpp2m", 25, "logsnr"), ("dpmpp2m", 15, "logsnr"), ("dpmpp2m", 10, "logsnr"), ("dpmpp2m", 5, "logsnr")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pm10m", required=True)
    ap.add_argument("--args", required=True, help="args.txt of the trained run (architecture)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--variant", default="cross")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    ap.add_argument("--out", default="bench_local.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--grid", default=None, help="limit, e.g. 'dpmpp2m:10:logsnr,ddim:25:official'")
    a = ap.parse_args()
    sys.path[:0] = [a.pm10m, os.path.join(REPO, "model2"), HERE]
    try:
        import mamba_ssm  # noqa: F401
    except ImportError:
        sys.modules["mamba_ssm"] = types.SimpleNamespace(Mamba=None)
    import torch
    import models.denoise_diffusion as dd
    import run_variant
    import samplers as S
    run_variant.drop_singleton_mask(dd)
    from two_stream_unet import make_unet
    cls = make_unet(run_variant.ALIASES.get(a.variant, a.variant)) if a.variant != "baseline" else dd.Unet1D
    args = argparse.Namespace(**json.load(open(a.args)))
    dev = a.device
    grid = GRID if not a.grid else [(g.split(":")[0], int(g.split(":")[1]), g.split(":")[2]) for g in a.grid.split(",")]
    sync = torch.cuda.synchronize if dev.startswith("cuda") else (lambda: None)
    unet = cls(dim=args.unet_dim, dim_mults=(1, 2, 4, 8), channels=args.bs_dim, remap_noise=getattr(args, "remap_noise", True),
               condition=True, guide=args.xyz_guide, guide_dim=6 if args.xyz_guide else 0, condition_dim=768,
               encoder_type=getattr(args, "encoder_type", "none"), num_layer=getattr(args, "num_layer", None))

    class NoPosi(torch.nn.Module):
        def forward(self, *x, **k):
            raise RuntimeError("stage 1 is not timed here")
    m = dd.GaussianDiffusion1D_piano2pose(unet, NoPosi(), seq_length=240, timesteps=args.timesteps, objective="pred_v")
    if a.ckpt:
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["state_dict"]
        m.load_state_dict({k: v for k, v in sd.items() if not k.startswith("piano2posi.")}, strict=False)
    m = m.to(dev).eval()
    cond = torch.randn(1, 768, 240, device=dev)
    guide = torch.randn(1, 6, 240, device=dev) * 0.3
    sched = S.Schedule(m.alphas_cumprod)
    import contextlib
    ac = contextlib.nullcontext() if a.amp == "none" else torch.autocast("cuda", dtype=torch.bfloat16 if a.amp == "bf16" else torch.float16)

    def denoise(x, t):
        with ac:
            return m.model_predictions(x, torch.full((1,), t, device=dev, dtype=torch.long), None, cond, guide,
                                       clip_x_start=True).pred_x_start.float()
    res = {"gpu": torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu", "torch": torch.__version__, "amp": a.amp, "runs": []}
    with torch.no_grad():
        m.model.set_xcond(cond)
        for _ in range(3):
            denoise(torch.randn(1, args.bs_dim, 240, device=dev), 500)        # warm-up
        for sampler, steps, spacing in grid:
            ts = []
            for r in range(a.repeats if steps < 1000 else 1):
                x_T = torch.randn(1, args.bs_dim, 240, device=dev)
                sync()
                t0 = time.perf_counter()
                if sampler == "official":
                    m.p_sample_loop((1, args.bs_dim, 240), cond, guide)
                else:
                    m.model.set_xcond(cond)
                    S.run(sampler, denoise, sched, x_T, steps, spacing=spacing)
                sync()
                ts.append(time.perf_counter() - t0)
            row = dict(sampler=sampler, steps=steps, spacing=spacing, seconds=statistics.median(ts))
            res["runs"].append(row)
            print(f"{sampler:9s} {spacing:8s} {steps:5d} steps  {row['seconds']:7.2f} s", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("->", a.out)


if __name__ == "__main__":
    main()
