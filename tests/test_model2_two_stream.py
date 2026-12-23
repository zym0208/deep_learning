"""Two-stream Model 2 variants (self / cross / gated / s2cdiff) on CPU with a tiny U-Net.
    PM10M_ROOT=/path/to/PianoMotion10M pytest tests/test_model2_two_stream.py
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

import models.denoise_diffusion as dd  # noqa: E402
from models.denoise_diffusion import GaussianDiffusion1D_piano2pose, Unet1D  # noqa: E402
from hcaa_unet import Unet1D_HCAA  # noqa: E402
import two_stream_unet as tsu  # noqa: E402
import run_variant  # noqa: E402

KW = dict(dim=16, dim_mults=(1, 2, 4, 8), channels=96, condition=True, guide=True, guide_dim=6,
          condition_dim=32, encoder_type="transformer", num_layer=1)
B, N = 2, 240


class FakePosi(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(1, 32)

    def forward(self, audio, n, return_hidden=True):
        h = self.lin(torch.linspace(0, 1, n)[None, :, None].expand(audio.shape[0], n, 1))
        return torch.tanh(h[..., :6]), h


def run(net, x, guide, cond, t):
    net.set_xcond(cond)
    return net(x, t, None, cond, guide)


def inputs(seed=0, b=B):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(b, 96, N, generator=g), torch.randn(b, 6, N, generator=g),
            torch.randn(b, 32, N, generator=g), torch.randint(0, 1000, (b,), generator=g))


@pytest.mark.parametrize("fusion", tsu.FUSIONS)
def test_interface_and_hand_coupling(fusion):
    torch.manual_seed(0)
    net = tsu.make_unet(fusion)(**KW).eval()
    x, g, c, t = inputs()
    with torch.no_grad():
        y = run(net, x, g, c, t)
        assert y.shape == (B, 96, N)
        x2 = x.clone(); x2[:, 48:] += 1.0            # change the left hand only
        y2 = run(net, x2, g, c, t)
    moved = (y2[:, :48] - y[:, :48]).abs().max().item()
    if fusion == "self":
        assert moved < 1e-5                          # control: no information path between hands
    elif fusion == "gated":
        assert moved < 1e-5                          # gate starts closed = exactly the control
    else:
        assert moved > 1e-6


def test_gated_starts_as_self_and_opens():
    torch.manual_seed(0)
    gated = tsu.make_unet("gated")(**KW).eval()
    ctrl = tsu.make_unet("self")(**KW).eval()
    missing, unexpected = ctrl.load_state_dict(gated.state_dict(), strict=False)
    assert not missing and all(k.startswith("hand_gated_attn.") for k in unexpected)
    x, g, c, t = inputs()
    with torch.no_grad():
        assert torch.allclose(run(gated, x, g, c, t), run(ctrl, x, g, c, t), atol=1e-6)
    # after one optimiser step the gate is no longer zero, so the hands are coupled
    diff = GaussianDiffusion1D_piano2pose(gated.train(), FakePosi(), seq_length=N, timesteps=4,
                                          objective="pred_v")
    diff(x, audio=torch.zeros(B, 16000)).backward()
    assert gated.hand_gated_attn.gate.grad.abs().sum() > 0
    assert tsu.fusion_report(gated)["gate_mean_abs"] == 0.0


def test_december_checkpoints_load():
    """self / cross have the same parameter names as the classes used for m2_selfattn / m2_hcaa."""
    torch.manual_seed(0)
    old = Unet1D_HCAA(**KW)
    for fusion in ("self", "cross"):
        new = tsu.make_unet(fusion)(**KW)
        new.load_state_dict(old.state_dict(), strict=True)
    x, g, c, t = inputs()
    new = tsu.make_unet("cross")(**KW).eval()
    new.load_state_dict(old.state_dict())
    with torch.no_grad():
        assert torch.allclose(run(old.eval(), x, g, c, t), run(new, x, g, c, t), atol=1e-6)


def test_s2cdiff_matches_s2c_source():
    """Our MultiheadFusionAttn computes the same as S2C's diff_multiAttention.py (copied weights)."""
    s2c_dir = Path(__file__).resolve().parents[1] / "third_party" / "S2C" / "models"
    sys.path.insert(0, str(s2c_dir))
    try:
        from diff_multiAttention import MultiheadFusionAttn as S2CAttn
    finally:
        sys.path.remove(str(s2c_dir))
    torch.manual_seed(0)
    ref, ours = S2CAttn(64, 8, 12).eval(), tsu.MultiheadFusionAttn(64, 8).eval()
    names = {"q_proj_left": "q_self", "k_proj_left": "k_self", "v_proj_left": "v_self",
             "q_proj_right": "q_other", "k_proj_right": "k_other", "v_proj_right": "v_other",
             "lambda_q_left": "lambda_q_self", "lambda_k_left": "lambda_k_self",
             "lambda_q_right": "lambda_q_other", "lambda_k_right": "lambda_k_other"}
    sd = {}
    for k, v in ref.state_dict().items():
        head, _, tail = k.partition(".")
        sd[(names.get(head, head) + ("." + tail if tail else ""))] = v
    ours.load_state_dict(sd, strict=True)
    a, b = torch.randn(2, 64, 30), torch.randn(2, 64, 30)
    with torch.no_grad():
        assert torch.allclose(ref(a, b), ours(a, b), atol=1e-5)


@pytest.mark.parametrize("fusion", tsu.FUSIONS)
def test_loss_backward_sample(fusion):
    torch.manual_seed(0)
    net = tsu.make_unet(fusion)(**KW)
    diff = GaussianDiffusion1D_piano2pose(net, FakePosi(), seq_length=N, timesteps=4, objective="pred_v")
    x, *_ = inputs()
    loss = diff(x, audio=torch.zeros(B, 16000))
    loss.backward()
    assert torch.isfinite(loss) and net.hand_emb.grad.abs().sum() > 0
    diff.eval()
    pose, guide = diff.sample(torch.zeros(1, 16000), N, 1)
    assert pose.shape == (1, 96, N) and guide.shape == (1, 6, N)


def test_no_singleton_mask_matches_training_batch():
    """With the patch a batch of one gives the same denoiser output as inside a batch of two."""
    torch.manual_seed(0)
    orig = dd.Unet1D.set_xcond
    try:
        net = Unet1D(**KW).eval()
        x, g, c, t = inputs(b=2)
        c[1] = c[0]; x[1] = x[0]; g[1] = g[0]; t[1] = t[0]
        with torch.no_grad():
            pair = run(net, x, g, c, t)[0]
            single_masked = run(net, x[:1], g[:1], c[:1], t[:1])[0]
            run_variant.drop_singleton_mask(dd)
            single = run(net, x[:1], g[:1], c[:1], t[:1])[0]
        assert torch.allclose(single, pair, atol=1e-5)
        assert not torch.allclose(single_masked, pair, atol=1e-5)   # the mask does change it
    finally:
        dd.Unet1D.set_xcond = orig


def test_train_patches_apply_to_official_script():
    src = Path(ROOT, "train_diffusion.py").read_text()
    out = run_variant.patch_train(src)
    assert "range(start_iter, args.iterations)" in out and "final_state.pt" in out
    compile(out, "train_diffusion.py", "exec")
    assert run_variant.patch_train(out) == out                    # idempotent
    i_last, i_best = out.index("last_state.pt"), out.index("if iteration % args.save_every_n_iteration")
    assert i_last < i_best
