"""Model 2 variant: the PianoMotion10M denoising U-Net with S2C's hand cross-attention (HCAA).

Baseline (PianoMotion10M Unet1D): ONE U-Net sees both hands at once, 96 channels =
right 48 + left 48 MANO pose values, plus the 6-d wrist guide (right xyz, left xyz).

This variant, in the spirit of S2C (arXiv 2504.09885):
  * each hand goes through the U-Net as its own stream (48 channels + its own 3-d guide);
  * the two streams SHARE all U-Net weights; a learned hand embedding (right / left) is added
    to the timestep embedding so the network knows which hand it is denoising;
  * at the bottleneck each hand attends to the other hand (CrossAttentionFusion, copied from
    S2C's models/denoise_diffusion.py, same as S2C feature_fusion=2:
    cross-attention -> mid_block1 -> mid_attn -> mid_block2).

Everything else is unchanged: same audio condition (frozen HuBERT -> piano2posi), same
diffusion (pred_v, 1000 steps), same input/output shape (B, 96, N), so train_diffusion.py,
eval.py and cache_predictions_m2.py work as they are (see model2/run_variant.py).
Shared weights keep the parameter count close to the baseline (+ the cross-attention block);
compute per step is about 2x because the U-Net runs once per hand.
"""
import torch
from torch import nn

from models.denoise_diffusion import Unet1D


class CrossAttentionFusion(nn.Module):
    """S2C's hand cross-attention, unchanged: x_self attends to x_other, residual + LayerNorm, MLP."""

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


class Unet1D_HCAA(Unet1D):
    """Drop-in replacement for Unet1D: same constructor arguments, same (B, 96, N) in and out."""

    def __init__(self, dim, channels=96, guide=True, guide_dim=6, self_condition=False, **kw):
        assert channels % 2 == 0, "channels must be right + left"
        assert not self_condition, "self-conditioning is not used by Model 2"
        assert (not guide) or guide_dim == 6, "guide must be right xyz + left xyz"
        # build the parent as a ONE-hand U-Net: 48 pose channels, 3-d guide
        super().__init__(dim, channels=channels // 2, guide=guide, guide_dim=3 if guide else 0,
                         self_condition=False, **kw)
        self.half = channels // 2
        self.channels = channels                  # what GaussianDiffusion1D sees: both hands
        time_dim = self.time_mlp[-1].out_features
        self.hand_emb = nn.Parameter(0.02 * torch.randn(2, time_dim))   # 0 = right, 1 = left
        mid_dim = self.mid_block1.block1.proj.in_channels
        self.hand_cross_attn = CrossAttentionFusion(mid_dim)

    def forward(self, x, time, x_self_cond=None, x_cond=None, guide=None):
        B, h = x.shape[0], self.half
        # stack the two hands along the batch: [right (B), left (B)]
        x = torch.cat([x[:, :h], x[:, h:]], 0)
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

        # bottleneck: each hand attends to the other hand
        other = torch.cat([x[B:], x[:B]], 0)
        x = self.hand_cross_attn(x, other)
        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)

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
