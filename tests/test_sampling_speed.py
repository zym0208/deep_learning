"""Few-step samplers (experiments/sampling_speed).

1. Exactness on a Gaussian toy problem: with the exact posterior-mean denoiser every sampler must
   return samples with the data mean and standard deviation, even with few steps.
2. ddpm with 1000 steps is the official p_sample_loop (same random stream -> same output).
3. run_fast.patch drives a real (tiny) PianoMotion10M diffusion model: shapes, NFE count, seeds.
Parts 2-3 need PM10M_ROOT (PianoMotion10M code); part 1 needs only torch.
"""
import math
import os
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
HERE = Path(__file__).resolve().parents[1] / "experiments" / "sampling_speed"
sys.path.insert(0, str(HERE))
import samplers as S  # noqa: E402


def cosine_ab(T=1000, s=0.008):
    x = torch.linspace(0, T, T + 1, dtype=torch.float64)
    ab = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
    ab = ab / ab[0]
    betas = torch.clip(1 - ab[1:] / ab[:-1], 0, 0.999)
    return torch.cumprod(1 - betas, 0)


MU, SD = 0.3, 0.1


def oracle(ab):
    """Exact E[x0 | x_t] for x0 ~ N(MU, SD^2) per dimension."""
    def denoise(x, t):
        a, v = ab[t].sqrt(), 1 - ab[t]
        k = a * SD ** 2 / (a ** 2 * SD ** 2 + v)
        return (MU + k * (x - a * MU)).float().clamp(-1, 1)
    return denoise


@pytest.mark.parametrize("name,steps,spacing,tol", [("ddpm", 1000, "official", 0.004), ("ddim", 250, "official", 0.005),
                                                    ("ddim", 100, "logsnr", 0.006), ("dpmpp2m", 15, "logsnr", 0.004),
                                                    ("dpmpp2m", 25, "logsnr", 0.004)])
def test_gaussian_exact(name, steps, spacing, tol):
    ab = cosine_ab()
    sched = S.Schedule(ab)
    g = torch.Generator().manual_seed(0)
    x_T = torch.randn(20000, 4, generator=g)
    x = S.run(name, oracle(ab), sched, x_T, steps, generator=g, spacing=spacing)
    assert abs(x.mean().item() - MU) < 0.003
    assert abs(x.std().item() - SD) < tol, x.std().item()


def test_official_grid_shrinks_variation():
    """Documented failure mode: 10 steps on the official grid keep only ~half the data SD."""
    ab = cosine_ab()
    g = torch.Generator().manual_seed(0)
    x = S.ddim(oracle(ab), S.Schedule(ab), torch.randn(20000, 4, generator=g), 10)
    assert x.std().item() < 0.6 * SD


def test_dpmpp_logsnr_spacing():
    ab = cosine_ab()
    sched = S.Schedule(ab)
    ts = S.timesteps_logsnr(sched, 10)
    assert len(ts) == 11 and ts[0] == 999 and ts[-1] == -1 and all(a > b for a, b in zip(ts, ts[1:]))
    x = S.dpmpp2m(oracle(ab), sched, torch.randn(20000, 4, generator=torch.Generator().manual_seed(1)), 15, "logsnr")
    assert abs(x.std().item() - SD) < 0.004


def test_nfe_equals_steps():
    ab = cosine_ab()
    calls = []
    den = oracle(ab)
    for name in ("ddpm", "ddim", "dpmpp2m"):
        for sp in S.SPACINGS:
            k = 25
            calls.clear()
            S.run(name, lambda x, t: calls.append(t) or den(x, t), S.Schedule(ab), torch.randn(4, 2), k,
                  generator=torch.Generator().manual_seed(0), spacing=sp)
            assert len(calls) == k and calls[0] == 999 and len(set(calls)) == k, (name, sp, calls)
            assert calls[-1] == (39 if sp == "official" else 0), (name, sp, calls[-3:])


# ------------------------------------------------------------------ against the official code
ROOT = os.environ.get("PM10M_ROOT")
needs_pm = pytest.mark.skipif(not ROOT or not Path(ROOT, "models", "denoise_diffusion.py").exists(),
                              reason="set PM10M_ROOT")


def _pm():
    sys.path.insert(0, ROOT)
    if "mamba_ssm" not in sys.modules:
        try:
            import mamba_ssm  # noqa: F401
        except ImportError:
            sys.modules["mamba_ssm"] = types.SimpleNamespace(Mamba=None)
    import models.denoise_diffusion as dd
    return dd


class FakePosi(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(1, 32)

    def forward(self, audio, n, return_hidden=True):
        h = self.lin(torch.linspace(0, 1, n)[None, :, None].expand(audio.shape[0], n, 1))
        return torch.tanh(h[..., :6]), h


def _tiny(dd, T=50):
    torch.manual_seed(0)
    unet = dd.Unet1D(dim=16, dim_mults=(1, 2, 4, 8), channels=96, condition=True, guide=True, guide_dim=6,
                     condition_dim=32, encoder_type="transformer", num_layer=1)
    return dd.GaussianDiffusion1D_piano2pose(unet, FakePosi(), seq_length=48, timesteps=T, objective="pred_v").eval()


@needs_pm
def test_ddpm_full_matches_official():
    dd = _pm()
    m = _tiny(dd)
    with torch.no_grad():
        guide, cond = m.piano2posi(torch.zeros(1, 10), 48, return_hidden=True)
        guide, cond = guide.permute(0, 2, 1), cond.permute(0, 2, 1)
        torch.manual_seed(5)
        ref = m.p_sample_loop((1, 96, 48), cond, guide)
        torch.manual_seed(5)
        x_T = torch.randn(1, 96, 48)
        m.model.set_xcond(cond)
        den = lambda x, t: m.model_predictions(x, torch.full((1,), t, dtype=torch.long), None, cond, guide,
                                               clip_x_start=True).pred_x_start
        mine = S.ddpm(den, S.Schedule(m.alphas_cumprod), x_T, None, generator=None)
    assert torch.allclose(ref, mine, atol=1e-4), (ref - mine).abs().max()


@needs_pm
def test_run_fast_patch_on_tiny_model():
    dd = _pm()
    import importlib
    rf = importlib.import_module("run_fast")
    cls = dd.GaussianDiffusion1D_piano2pose
    saved = (cls.p_sample_loop, cls.sample)
    try:
        outs = {}
        for sampler, steps in (("ddim", 10), ("dpmpp2m", 10), ("official", 50)):
            cls.p_sample_loop, cls.sample = saved
            a = types.SimpleNamespace(sampler=sampler, steps=steps, eta=0.0, spacing="logsnr", sample_seed=0, amp="none")
            rf.LOG["clips"].clear()
            rf.STATE["call"] = 0
            assert rf.patch(cls, a) == "pm10m"
            m = _tiny(dd)
            with torch.no_grad():
                pose, guide = m.sample(torch.zeros(1, 10), 48, 1)
                pose2, _ = m.sample(torch.zeros(1, 10), 48, 1)
            assert pose.shape == (1, 96, 48) and torch.isfinite(pose).all()
            assert [c["nfe"] for c in rf.LOG["clips"]] == [steps, steps]
            assert all("sample_s" in c for c in rf.LOG["clips"])
            assert not torch.allclose(pose, pose2)              # clip 0 and clip 1 get different noise
            outs[sampler] = pose
        assert (outs["ddim"] - outs["dpmpp2m"]).abs().max() < 0.5    # same x_T, both deterministic ODE solvers
    finally:
        cls.p_sample_loop, cls.sample = saved
