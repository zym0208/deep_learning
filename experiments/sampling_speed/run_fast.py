"""Run a prediction script with a few-step sampler and per-clip timing, without editing the
PianoMotion10M / S2C code.

Model 2 family (run from the PianoMotion10M folder; everything after the sampler options goes to
model2/run_variant.py, so --variant / --no_singleton_mask work as there):
    python run_fast.py --sampler ddim --steps 25 -- --variant cross --no_singleton_mask \
        cache_predictions_m2.py --exp_path ... --ckpt ... --data_root ... --mode test --n_clips 197 --out OUT

S2C (run from the S2C folder with s2c_tools/cache_predictions.py copied in):
    python run_fast.py --family s2c --sampler dpmpp2m --steps 10 -- cache_predictions.py --out OUT ...

Sampler options: --sampler official|ddpm|ddim|dpmpp2m, --steps K, --eta (ddim), --spacing
official|uniform|logsnr (see samplers.py), --sample_seed S, --amp none|bf16|fp16.
"official" keeps the original p_sample_loop (1000 ancestral steps) and only adds the per-clip seed
and the timing. For every other sampler the initial noise x_T of clip k is drawn from a generator
seeded with (sample_seed, k), so all samplers start from the same noise for the same clip.

Writes OUT/timing.json: per clip the wall time of the whole model.sample call (stage 1 + denoising)
and of the denoising loop alone (CUDA-synchronised), the number of network evaluations, the GPU.
"""
from __future__ import annotations

import argparse
import atexit
import inspect
import json
import os
import runpy
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import samplers as S  # noqa: E402

LOG = {"clips": []}
STATE = {"call": 0}


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _autocast(amp):
    import contextlib
    import torch
    if amp == "none":
        return contextlib.nullcontext()
    dt = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.autocast("cuda", dtype=dt)


def _gen(seed, device):
    import torch
    g = torch.Generator(device=device)
    g.manual_seed(1_000_003 * seed + STATE["call"])
    return g


def patch(cls, a):
    """Replace cls.p_sample_loop (PianoMotion10M or S2C signature) and time cls.sample."""
    import torch
    params = list(inspect.signature(cls.p_sample_loop).parameters)
    dual = "model_other" in params
    orig_loop, orig_sample = cls.p_sample_loop, cls.sample

    def loop_single(self, shape, cond, guide):
        if a.sampler == "official":
            torch.manual_seed(1_000_003 * a.sample_seed + STATE["call"])
            return _timed_loop(lambda: orig_loop(self, shape, cond, guide), self.num_timesteps)
        self.model.set_xcond(cond)
        dev = self.betas.device
        x_T = torch.randn(shape, generator=_gen(a.sample_seed, dev), device=dev)
        b = shape[0]
        nfe = [0]

        def denoise(x, t):
            nfe[0] += 1
            tt = torch.full((b,), t, device=dev, dtype=torch.long)
            with _autocast(a.amp):
                out = self.model_predictions(x, tt, None, cond, guide, clip_x_start=True)
            return out.pred_x_start.float()
        return _timed_loop(lambda: S.run(a.sampler, denoise, S.Schedule(self.alphas_cumprod), x_T, a.steps,
                                         _gen(a.sample_seed + 7919, dev), eta=a.eta, spacing=a.spacing), nfe)

    def loop_dual(self, shape, cond, guide, cond_other, guide_other, model_other):
        if a.sampler == "official":
            torch.manual_seed(1_000_003 * a.sample_seed + STATE["call"])
            return _timed_loop(lambda: orig_loop(self, shape, cond, guide, cond_other, guide_other, model_other),
                               self.num_timesteps)
        self.model.set_xcond(cond)
        model_other.set_xcond(cond_other)
        dev = self.betas.device
        x_self = torch.randn(shape, generator=_gen(a.sample_seed, dev), device=dev)
        x_T = torch.cat([x_self, x_self.clone()], 1)          # S2C starts both hands from one draw
        c = shape[1]
        b = shape[0]
        nfe = [0]

        def denoise(x, t):
            nfe[0] += 1
            tt = torch.full((b,), t, device=dev, dtype=torch.long)
            with _autocast(a.amp):
                ps, po = self.model_predictions(x[:, :c], x[:, c:], tt, None, None, cond, guide, cond_other,
                                                guide_other, model_other, clip_x_start=True)
            return torch.cat([ps.pred_x_start, po.pred_x_start], 1).float()
        out = _timed_loop(lambda: S.run(a.sampler, denoise, S.Schedule(self.alphas_cumprod), x_T, a.steps,
                                        _gen(a.sample_seed + 7919, dev), eta=a.eta, spacing=a.spacing), nfe)
        return out[:, :c], out[:, c:]

    def sample(self, *args, **kw):
        _sync()
        t0 = time.perf_counter()
        r = orig_sample(self, *args, **kw)
        _sync()
        LOG["clips"][-1]["sample_s"] = time.perf_counter() - t0
        STATE["call"] += 1
        return r

    cls.p_sample_loop = loop_dual if dual else loop_single
    cls.is_ddim_sampling = False
    cls.sample = sample
    return "s2c" if dual else "pm10m"


def _timed_loop(fn, nfe):
    _sync()
    t0 = time.perf_counter()
    r = fn()
    _sync()
    n = nfe if isinstance(nfe, int) else nfe[0]
    LOG["clips"].append({"call": STATE["call"], "loop_s": time.perf_counter() - t0, "nfe": n})
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["pm10m", "s2c"], default="pm10m")
    ap.add_argument("--sampler", choices=["official", *S.SAMPLERS], required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--spacing", choices=list(S.SPACINGS), default="official")
    ap.add_argument("--sample_seed", type=int, default=0)
    ap.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    ap.add_argument("--run_variant", default=os.path.join(REPO, "model2", "run_variant.py"))
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    rest = a.rest[1:] if a.rest[:1] == ["--"] else a.rest
    out = next((rest[i + 1] for i, x in enumerate(rest[:-1]) if x == "--out"), ".")

    sys.path.insert(0, os.getcwd())
    import torch
    import models.denoise_diffusion as dd
    fam = patch(dd.GaussianDiffusion1D_piano2pose, a)
    assert fam == a.family, f"loaded a {fam} diffusion class but --family {a.family}"

    LOG.update(sampler=a.sampler, steps=a.steps if a.sampler != "official" else 1000, eta=a.eta,
               spacing=a.spacing, sample_seed=a.sample_seed, amp=a.amp, family=a.family, argv=rest,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               torch=torch.__version__)

    def dump():
        c = LOG["clips"][1:] or LOG["clips"]        # first clip includes CUDA warm-up
        if c:
            import statistics as st
            LOG["median_sample_s"] = st.median(x.get("sample_s", x["loop_s"]) for x in c)
            LOG["median_loop_s"] = st.median(x["loop_s"] for x in c)
            LOG["mean_nfe"] = sum(x["nfe"] for x in c) / len(c)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "timing.json"), "w") as f:
            json.dump(LOG, f, indent=1)
        print("timing:", {k: LOG.get(k) for k in ("sampler", "steps", "median_sample_s", "median_loop_s", "mean_nfe", "gpu")})
    atexit.register(dump)

    if a.family == "pm10m":
        sys.argv = [a.run_variant] + rest
        runpy.run_path(a.run_variant, run_name="__main__")
    else:
        sys.argv = rest
        runpy.run_path(rest[0], run_name="__main__")


if __name__ == "__main__":
    main()
