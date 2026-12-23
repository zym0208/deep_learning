"""Two-stream variants of the PianoMotion10M denoising U-Net (Model 2), one class for all fusions.

Every variant here runs each hand as its own stream through ONE shared U-Net (48 pose channels +
that hand's own 3-d wrist guide), with a learned right/left embedding added to the timestep
embedding. Only the bottleneck "fusion" differs, so the variants form a controlled ablation:

  self     control: the fusion block of `cross`, but each hand attends to itself (no exchange).
           Same parameters as `cross`. (= experiments/ablation/hcaa_unet.py, run m2_selfattn)
  cross    our first HCAA: x <- MLP(LN(MHA(q=self, k=v=other) + self)), projections shared by
           both hands, then mid_block1 -> mid_attn -> mid_block2 (S2C feature_fusion=2).
           (= model2/hcaa_unet.py, run m2_hcaa)
  gated    proposed fix: the `self` block first, then a zero-initialised, per-channel gated
           residual cross-attention: x <- x_s + tanh(g) * MHA(LN(x_s), LN(other_s)).
           At initialisation the network is exactly the `self` control, so the other hand's
           features enter only as far as training finds them useful (g is logged).
  s2cdiff  S2C's published fusion (feature_fusion=4, MultiheadFusionAttn): mid blocks first,
           then per-hand (not shared) projections; for hand h the output is
           softmax(Q_h K_h) V_h - lambda_h * softmax(Q_o K_o) V_o  (o = other hand),
           lambda_h = exp(lq1.lk1) - exp(lq2.lk2) + 0.1, causal mask, sub-LayerNorm, out-proj,
           MLP, no residual -- copied from third_party/S2C/models/diff_multiAttention.py.

The parameter names of `self` and `cross` match the classes used for the December runs
(hand_emb, hand_cross_attn.*), so those checkpoints load into this class.

Use through model2/run_variant.py (--variant self|cross|gated|s2cdiff); input/output stay
(B, 96, N) = right 48 + left 48, guide (B, 6, N) = right xyz + left xyz.
"""
import math

import torch
from torch import nn
import torch.nn.functional as F

from models.denoise_diffusion import Unet1D

FUSIONS = ("self", "cross", "gated", "s2cdiff")


class CrossAttentionFusion(nn.Module):
    """S2C's CrossAttentionFusion (feature_fusion=2): x_self attends to x_other, residual + LN, MLP."""

    def __init__(self, embed_dim, num_heads=8):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(nn.Linear(embed_dim, embed_dim * 2), nn.ReLU(),
                                 nn.Linear(embed_dim * 2, embed_dim))

    def forward(self, x_self, x_other):          # (B, C, n) each
        s, o = x_self.permute(0, 2, 1), x_other.permute(0, 2, 1)
        fused, _ = self.cross_attn(s, o, o)
        return self.mlp(self.norm(fused + s)).permute(0, 2, 1)


class GatedCrossAttention(nn.Module):
    """Pre-norm cross-attention added as a residual with a per-channel tanh gate that starts at 0."""

    def __init__(self, embed_dim, num_heads=8):
        super().__init__()
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.gate = nn.Parameter(torch.zeros(embed_dim))

    def forward(self, x_self, x_other):          # (B, C, n) each
        s, o = x_self.permute(0, 2, 1), x_other.permute(0, 2, 1)
        kv = self.norm_kv(o)
        a, _ = self.attn(self.norm_q(s), kv, kv)
        return x_self + (torch.tanh(self.gate) * a).permute(0, 2, 1)


class MultiheadFusionAttn(nn.Module):
    """S2C's differential hand attention (third_party/S2C/models/diff_multiAttention.py), same maths.
    Arguments are renamed self/other (S2C calls them left/right but passes (x_self, x_other))."""

    def __init__(self, embed_dim, num_heads=8, causal=True, lambda_init=0.1):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, embed_dim // num_heads
        self.scaling = self.head_dim ** -0.5
        self.causal, self.lambda_init = causal, lambda_init
        lin = lambda: nn.Linear(embed_dim, embed_dim, bias=False)
        self.q_self, self.k_self, self.v_self = lin(), lin(), lin()
        self.q_other, self.k_other, self.v_other = lin(), lin(), lin()
        self.out_proj = lin()
        for name in ("lambda_q_self", "lambda_k_self", "lambda_q_other", "lambda_k_other"):
            setattr(self, name, nn.Parameter(torch.zeros(self.head_dim).normal_(0, 0.1)))
        self.subln = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(nn.Linear(embed_dim, embed_dim * 2), nn.ReLU(),
                                 nn.Linear(embed_dim * 2, embed_dim))

    def lam(self):
        return (torch.exp(torch.sum(self.lambda_q_self * self.lambda_k_self))
                - torch.exp(torch.sum(self.lambda_q_other * self.lambda_k_other)) + self.lambda_init)

    def _attend(self, x, q, k, v):
        b, n, _ = x.shape
        sh = lambda t: t.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        w = sh(q(x)) * self.scaling @ sh(k(x)).transpose(-1, -2)
        if self.causal:
            w = w + torch.full((n, n), float("-inf"), device=x.device).triu(1)
        return F.softmax(w, -1) @ sh(v(x))           # (b, heads, n, head_dim)

    def forward(self, x_self, x_other):          # (B, C, n) each
        s, o = x_self.permute(0, 2, 1), x_other.permute(0, 2, 1)
        b, n, c = s.shape
        a = self._attend(s, self.q_self, self.k_self, self.v_self) \
            - self.lam().type_as(s) * self._attend(o, self.q_other, self.k_other, self.v_other)
        a = a.transpose(1, 2).reshape(b, n, c)
        return self.mlp(self.out_proj(self.subln(a))).permute(0, 2, 1)


class Unet1D_TwoStream(Unet1D):
    """Drop-in replacement for Unet1D (same constructor and forward), see the module docstring."""

    fusion = "cross"          # run_variant.py sets this on a subclass

    def __init__(self, dim, channels=96, guide=True, guide_dim=6, self_condition=False, **kw):
        assert channels % 2 == 0, "channels must be right + left"
        assert not self_condition, "self-conditioning is not used by Model 2"
        assert (not guide) or guide_dim == 6, "guide must be right xyz + left xyz"
        assert self.fusion in FUSIONS, self.fusion
        super().__init__(dim, channels=channels // 2, guide=guide, guide_dim=3 if guide else 0,
                         self_condition=False, **kw)
        self.half = channels // 2
        self.channels = channels                  # what GaussianDiffusion1D sees: both hands
        time_dim = self.time_mlp[-1].out_features
        self.hand_emb = nn.Parameter(0.02 * torch.randn(2, time_dim))   # 0 = right, 1 = left
        mid_dim = self.mid_block1.block1.proj.in_channels
        if self.fusion in ("self", "cross", "gated"):
            self.hand_cross_attn = CrossAttentionFusion(mid_dim)
        if self.fusion == "gated":
            self.hand_gated_attn = GatedCrossAttention(mid_dim)
        if self.fusion == "s2cdiff":              # S2C trains one model per hand: no sharing here
            self.hand_diff_attn = nn.ModuleList([MultiheadFusionAttn(mid_dim) for _ in range(2)])

    @staticmethod
    def _swap(x, B):
        """[right; left] stacked on the batch -> [left; right] (each hand's 'other' hand)."""
        return torch.cat([x[B:], x[:B]], 0)

    def fuse_and_mid(self, x, t, B):
        if self.fusion == "self":
            x = self.hand_cross_attn(x, x)
        elif self.fusion == "cross":
            x = self.hand_cross_attn(x, self._swap(x, B))
        elif self.fusion == "gated":
            x = self.hand_cross_attn(x, x)
            x = self.hand_gated_attn(x, self._swap(x, B))
        if self.fusion != "s2cdiff":
            x = self.mid_block1(x, t)
            x = self.mid_attn(x)
            x = self.mid_block2(x, t)
            return x
        x = self.mid_block1(x, t)                 # S2C fusion 4: mid blocks per hand first
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)
        o = self._swap(x, B)
        return torch.cat([self.hand_diff_attn[0](x[:B], o[:B]),
                          self.hand_diff_attn[1](x[B:], o[B:])], 0)

    def forward(self, x, time, x_self_cond=None, x_cond=None, guide=None):
        B, h = x.shape[0], self.half
        x = torch.cat([x[:, :h], x[:, h:]], 0)    # stack the hands on the batch: [right; left]
        if self.guide:
            guide = torch.cat([guide[:, :3], guide[:, 3:]], 0)
        if self.condition:
            if self.remap_noise:
                x = self.cond_feature_map(x.permute(0, 2, 1)).permute(0, 2, 1)
                x_cond = self.x_cond
            x = torch.cat((x_cond.repeat(2, 1, 1), x), dim=1)
        if self.guide:
            x = torch.cat([x, guide], 1)
        x = self.init_conv(x)
        r = x.clone()

        t = self.time_mlp(time)
        t = torch.cat([t + self.hand_emb[0], t + self.hand_emb[1]], 0)

        hs = []
        for block1, block2, attn, downsample in self.downs:
            x = block1(x, t)
            hs.append(x)
            x = block2(x, t)
            x = attn(x)
            hs.append(x)
            x = downsample(x)

        x = self.fuse_and_mid(x, t, B)

        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, hs.pop()), dim=1)
            x = block1(x, t)
            x = torch.cat((x, hs.pop()), dim=1)
            x = block2(x, t)
            x = attn(x)
            x = upsample(x)

        x = torch.cat((x, r), dim=1)
        x = self.final_res_block(x, t)
        x = self.final_conv(x)                    # (2B, 48, N)
        return torch.cat([x[:B], x[B:]], 1)       # (B, 96, N): right, left


def make_unet(fusion):
    """Unet1D subclass with the given fusion, for monkey-patching models.denoise_diffusion.Unet1D."""
    assert fusion in FUSIONS, fusion
    return type(f"Unet1D_{fusion}", (Unet1D_TwoStream,), {"fusion": fusion})


def fusion_report(unet):
    """Interpretable numbers to log for a trained fusion block (gate openness, S2C lambda)."""
    out = {}
    if getattr(unet, "fusion", None) == "gated":
        g = torch.tanh(unet.hand_gated_attn.gate.detach().float()).abs()
        out.update(gate_mean_abs=float(g.mean()), gate_max_abs=float(g.max()))
    if getattr(unet, "fusion", None) == "s2cdiff":
        out.update(lambda_right=float(unet.hand_diff_attn[0].lam()),
                   lambda_left=float(unet.hand_diff_attn[1].lam()))
    return out
