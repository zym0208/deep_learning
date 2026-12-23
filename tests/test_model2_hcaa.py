"""Model 2 HCAA variant on CPU with a tiny U-Net. Needs the PianoMotion10M code:
    PM10M_ROOT=/path/to/PianoMotion10M pytest tests/test_model2_hcaa.py
(skipped otherwise). mamba_ssm is stubbed because it needs CUDA."""
import os
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("einops")
ROOT = os.environ.get("PM10M_ROOT")
if not ROOT or not Path(ROOT, "models", "denoise_diffusion.py").exists():
    pytest.skip("set PM10M_ROOT to the PianoMotion10M code", allow_module_level=True)
sys.path.insert(0, ROOT)
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "model2"))
if "mamba_ssm" not in sys.modules:
    try:
        import mamba_ssm  # noqa: F401
    except ImportError:
        sys.modules["mamba_ssm"] = types.SimpleNamespace(Mamba=None)

from models.denoise_diffusion import GaussianDiffusion1D_piano2pose, Unet1D  # noqa: E402
from hcaa_unet import Unet1D_HCAA  # noqa: E402

KW = dict(dim=16, dim_mults=(1, 2, 4, 8), channels=96, condition=True, guide=True, guide_dim=6,
          condition_dim=32, encoder_type="transformer", num_layer=1)
B, N = 2, 240


class FakePosi(torch.nn.Module):
    """Stands in for the frozen piano2posi (HuBERT + position head)."""
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(1, 32)

    def forward(self, audio, n, return_hidden=True):
        h = self.lin(torch.linspace(0, 1, n)[None, :, None].expand(audio.shape[0], n, 1))
        return torch.tanh(h[..., :6]), h          # guide (B, n, 6), cond (B, n, 32)


def run(net, x, guide, cond, t):
    net.set_xcond(cond)
    return net(x, t, None, cond, guide)


def inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(B, 96, N, generator=g), torch.randn(B, 6, N, generator=g),
            torch.randn(B, 32, N, generator=g), torch.randint(0, 1000, (B,), generator=g))


def test_same_interface_as_baseline():
    torch.manual_seed(0)
    base, hcaa = Unet1D(**KW).eval(), Unet1D_HCAA(**KW).eval()
    x, g, c, t = inputs()
    assert run(base, x, g, c, t).shape == run(hcaa, x, g, c, t).shape == (B, 96, N)
    assert hcaa.channels == 96 and not hcaa.self_condition
    nb = sum(p.numel() for p in base.parameters())
    nh = sum(p.numel() for p in hcaa.parameters())
    extra = sum(p.numel() for p in hcaa.hand_cross_attn.parameters()) + hcaa.hand_emb.numel()
    assert nh - extra < nb            # shared U-Net is a bit smaller (48 instead of 96 channels)


def test_hands_talk_only_through_cross_attention():
    torch.manual_seed(0)
    net = Unet1D_HCAA(**KW).eval()
    x, g, c, t = inputs()
    with torch.no_grad():
        y = run(net, x, g, c, t)
        x2 = x.clone(); x2[:, 48:] += 1.0                  # change the left hand only
        y2 = run(net, x2, g, c, t)
        assert (y2[:, :48] - y[:, :48]).abs().max() > 1e-6     # right hand output reacts
        # without the cross-attention the right hand would not see the left hand
        net.hand_cross_attn = torch.nn.Identity()
        net.hand_cross_attn.forward = lambda s, o: s
        y = run(net, x, g, c, t); y2 = run(net, x2, g, c, t)
        assert torch.allclose(y2[:, :48], y[:, :48], atol=1e-5)


def test_diffusion_loss_backward_and_sample():
    torch.manual_seed(0)
    net = Unet1D_HCAA(**KW)
    diff = GaussianDiffusion1D_piano2pose(net, FakePosi(), seq_length=N, timesteps=4, objective="pred_v")
    x, *_ = inputs()
    audio = torch.zeros(B, 16000)
    loss = diff(x, audio=audio)
    loss.backward()
    assert torch.isfinite(loss)
    assert net.hand_cross_attn.cross_attn.in_proj_weight.grad.abs().sum() > 0
    assert net.hand_emb.grad.abs().sum() > 0
    diff.eval()
    pose, guide = diff.sample(audio, N, B)
    assert pose.shape == (B, 96, N) and guide.shape == (B, 6, N)


def test_resume_patch_applies_to_official_script():
    from run_variant import patch_resume
    src = Path(ROOT, "train_diffusion.py").read_text()
    out = patch_resume(src)
    assert "range(start_iter, args.iterations)" in out
    compile(out, "train_diffusion.py", "exec")
    # the start iteration comes from the checkpoint name
    model_path = "piano2pose-iter=3000-val_loss=0.0123000000000000.ckpt"
    assert int(model_path.split('iter=')[1].split('-')[0]) + 1 == 3001


def test_resume_patch_skips_fixed_script():
    from run_variant import patch_resume
    src = "start_iter = 5\npbar = tqdm(range(start_iter, args.iterations))\n"
    assert patch_resume(src) == src
