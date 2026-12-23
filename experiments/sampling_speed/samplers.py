"""Few-step samplers for the PianoMotion10M / S2C pose diffusion models (no retraining).

Both models are trained with the cosine schedule, T = 1000 and the v objective. The official
code samples with 1000 ancestral DDPM steps (p_sample_loop). Its `ddim_sample` cannot be used as
it is: it never calls `set_xcond`, so the conditioning the U-Net reads is missing or stale (and
S2C's dual-hand model has no DDIM path at all). This module re-implements sampling around one
function

    denoise(x_t, t) -> x0_hat          (t: int timestep in 0..T-1, x0_hat clipped to [-1, 1])

so every sampler sees exactly the same network calls. Samplers:

  ddpm      ancestral sampling on a sub-sequence of timesteps (respaced DDPM; with steps = T it
            is the official p_sample_loop, same formulas and clipping)
  ddim      DDIM (Song et al., 2021), eta = 0 (deterministic) by default
  dpmpp2m   DPM-Solver++(2M) (Lu et al., 2022), multistep second order in x0 space, with the
            first and last step first order

Timestep spacing (all samplers):
  official  the official DDIM grid linspace(-1, T-1, steps+1): the last network call is at
            t = T/steps - 1 (t = 99 for 10 steps) and its x0 estimate is returned as the sample
  uniform   evenly spaced from T-1 down to 0 inclusive (last call at t = 0)
  logsnr    evenly spaced in log-SNR from t = T-1 to t = 0
Returning E[x0 | x_t] from a still-noisy t (the official grid) shrinks the sample's variation:
with an exact denoiser on Gaussian toy data, 10 official-grid steps keep only half the data's
standard deviation, whatever the solver (tests/test_sampling_speed.py, toy_check.py).

All samplers start from the same x_T (pass `x_T`), so differences between them come from the
solver and not from the noise draw. One network evaluation (NFE) per step for every sampler.
"""
from __future__ import annotations

import math

import torch

SAMPLERS = ("ddpm", "ddim", "dpmpp2m")


class Schedule:
    def __init__(self, alphas_cumprod):
        ab = alphas_cumprod.detach().double().cpu()
        self.ab = ab
        self.T = len(ab)

    def alpha(self, t):            # sqrt(abar_t); t may be -1 (=> clean data)
        return 1.0 if t < 0 else float(self.ab[t].sqrt())

    def sigma(self, t):
        return 0.0 if t < 0 else float((1 - self.ab[t]).sqrt())

    def lam(self, t):
        return math.log(self.alpha(t) / self.sigma(t))


def timesteps_uniform(T, steps):
    """Official DDIM spacing: [T-1, ..., 0, -1] with `steps` network calls."""
    ts = torch.linspace(-1, T - 1, steps=steps + 1).int().tolist()
    return list(reversed(ts))


def timesteps_logsnr(sched: Schedule, steps):
    """Timesteps evenly spaced in log-SNR between t = T-1 and t = 0, ending at -1 (clean)."""
    lam = torch.tensor([sched.lam(t) for t in range(sched.T)])
    targets = torch.linspace(float(lam[-1]), float(lam[0]), steps)
    ts = [int(torch.argmin((lam - v).abs())) for v in targets]
    out = []
    for t in ts:                                   # strictly decreasing, unique
        if not out or t < out[-1]:
            out.append(t)
    while len(out) < steps:                        # fill if rounding merged steps
        gaps = [(out[i] - out[i + 1], i) for i in range(len(out) - 1)]
        g, i = max(gaps)
        out.insert(i + 1, out[i] - g // 2)
    return out[:steps] + [-1]


@torch.no_grad()
def timesteps_t0(T, steps):
    """Evenly spaced from T-1 down to 0 inclusive, so the last network call is at t = 0."""
    if steps == 1:
        return [T - 1, -1]
    ts = torch.linspace(T - 1, 0, steps).round().int().tolist()
    return ts + [-1]


SPACINGS = ("official", "uniform", "logsnr")


def timesteps(sched: Schedule, steps, spacing="official"):
    if spacing == "official":
        return timesteps_uniform(sched.T, steps)
    if spacing == "uniform":
        return timesteps_t0(sched.T, steps)
    if spacing == "logsnr":
        return timesteps_logsnr(sched, steps)
    raise ValueError(spacing)


@torch.no_grad()
def ddpm(denoise, sched: Schedule, x_T, steps=None, generator=None, spacing="official"):
    """Ancestral sampling on the sub-sequence; steps=None or T reproduces p_sample_loop."""
    ts = timesteps(sched, steps or sched.T, spacing)
    x = x_T
    for t, s in zip(ts[:-1], ts[1:]):              # t -> s (s < t; s = -1 means clean)
        x0 = denoise(x, t)
        if s < 0:
            x = x0
            break
        ab_t, ab_s = float(sched.ab[t]), float(sched.ab[s])
        beta = 1 - ab_t / ab_s                     # effective beta of the respaced chain
        c0 = math.sqrt(ab_s) * beta / (1 - ab_t)
        ct = math.sqrt(ab_t / ab_s) * (1 - ab_s) / (1 - ab_t)
        var = beta * (1 - ab_s) / (1 - ab_t)
        noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
        x = c0 * x0 + ct * x + math.sqrt(max(var, 1e-20)) * noise
    return x


@torch.no_grad()
def ddim(denoise, sched: Schedule, x_T, steps, eta=0.0, generator=None, spacing="official"):
    ts = timesteps(sched, steps, spacing)
    x = x_T
    for t, s in zip(ts[:-1], ts[1:]):
        x0 = denoise(x, t)
        if s < 0:
            return x0
        ab_t, ab_s = float(sched.ab[t]), float(sched.ab[s])
        eps = (x - math.sqrt(ab_t) * x0) / math.sqrt(1 - ab_t)      # re-derived from clipped x0
        sig = eta * math.sqrt((1 - ab_t / ab_s) * (1 - ab_s) / (1 - ab_t))
        c = math.sqrt(max(1 - ab_s - sig ** 2, 0.0))
        x = math.sqrt(ab_s) * x0 + c * eps
        if sig > 0:
            x = x + sig * torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
    return x


@torch.no_grad()
def dpmpp2m(denoise, sched: Schedule, x_T, steps, spacing="official"):
    ts = timesteps(sched, steps, spacing)
    x, x0_prev, h_prev = x_T, None, None
    for i, (t, s) in enumerate(zip(ts[:-1], ts[1:])):
        x0 = denoise(x, t)
        if s < 0:                                   # last call: return the clean estimate
            return x0
        h = sched.lam(s) - sched.lam(t)
        last = ts[i + 2] < 0 if i + 2 < len(ts) else True
        if x0_prev is None or last:
            D = x0
        else:
            r = h_prev / h
            D = (1 + 1 / (2 * r)) * x0 - (1 / (2 * r)) * x0_prev
        x = (sched.sigma(s) / sched.sigma(t)) * x - sched.alpha(s) * math.expm1(-h) * D
        x0_prev, h_prev = x0, h
    return x


def run(name, denoise, sched, x_T, steps, generator=None, **kw):
    if name == "ddpm":
        return ddpm(denoise, sched, x_T, steps, generator, kw.get("spacing", "official"))
    if name == "ddim":
        return ddim(denoise, sched, x_T, steps, kw.get("eta", 0.0), generator, kw.get("spacing", "official"))
    if name == "dpmpp2m":
        return dpmpp2m(denoise, sched, x_T, steps, kw.get("spacing", "official"))
    raise ValueError(name)
