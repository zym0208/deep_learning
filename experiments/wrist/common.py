"""Shared pieces of the stage 1 (wrist position) experiments.

Stage 1 of Model 2 is PianoMotion10M's Piano2Posi: frozen HuBERT-base features (768-d, 30 fps)
-> Linear(768, 512) -> 4-layer Transformer encoder + decoder -> tanh -> 6 numbers
(right xyz, left xyz), in units of metres / [1.5, 1.5, 25].

WristNet below has the same layers and the same parameter names as Piano2Posi, so a trained
WristNet can be written into a Piano2Posi checkpoint (export_posi.py) and used by stage 2.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

SCALE = np.array([1.5, 1.5, 25.0], dtype=np.float32)   # PianoMotion10M train.py position scale
FPS = 30
WIN = 240                                               # 8 s windows, as in m2f_posi_tf4


# ---------------------------------------------------------------- splits and files

def split_clips(data_root, phase):
    """[(up, video, seq)] for train / valid / test, as PianoMotion10M's PianoPose lists them."""
    root = Path(data_root)
    out = []
    for line in open(root / f"{phase}.txt"):
        if not line.strip():
            continue
        up, video = line.split()
        d = root / "annotation" / up / video
        if not d.is_dir():
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".json"):
                out.append((up, video, f[:-5]))
    return out


def feat_path(feat_root, up, video, seq):
    return Path(feat_root) / up / video / f"{seq}.npy"


def test_items(cache_dir):
    """The 197 evaluation clips, in the order every earlier evaluation used."""
    return json.load(open(Path(cache_dir) / "splits.json"))["test"]


# ---------------------------------------------------------------- labels

def load_annotation(path, adjust=True):
    """(right, left, fps): (N, 4) arrays [valid, x, y, z] in metres, PianoPose's --adjust applied."""
    ann = json.load(open(path))
    r = np.asarray(ann["right"], dtype=np.float32)[:, :4].copy()
    l = np.asarray(ann["left"], dtype=np.float32)[:, :4].copy()
    if adjust:
        off = np.asarray(ann["adjust"], dtype=np.float32)[1:3]
        r[:, 2:4] += off
        l[:, 2:4] += off
    return r, l, float(ann.get("fps", FPS))


def resample(x, n_out, mode="time", fps=FPS, n_in=None):
    """Resample (N, C) frames to n_out frames at 30 fps with linear interpolation, like PianoPose
    (which linearly interpolates [valid, x, y, z] together and then keeps frames with valid == 1).
    mode 'time': output frame i is at time i / 30 s; mode 'prop': spread over the whole clip."""
    n_in = len(x) if n_in is None else n_in
    if mode == "time":
        src = np.arange(n_out) * (fps / FPS)
    else:
        src = np.arange(n_out) * (n_in - 1) / max(n_out - 1, 1)
    src = np.clip(src, 0, n_in - 1)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, n_in - 1)
    w = (src - i0)[:, None].astype(np.float32)
    return x[i0] * (1 - w) + x[i1] * w


def interp_like_torch(x, n_out):
    """F.interpolate(x.T[None], n_out, mode='linear', align_corners=False)[0].T for (N, C) x:
    how PianoPose brings poses (and, in the feature version, HuBERT features) to 30 fps."""
    n_in = len(x)
    if n_out == n_in:
        return np.asarray(x, dtype=np.float32)
    src = np.clip((np.arange(n_out) + 0.5) * n_in / n_out - 0.5, 0, n_in - 1)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, n_in - 1)
    w = (src - i0)[:, None].astype(np.float32)
    return np.asarray(x[i0], dtype=np.float32) * (1 - w) + np.asarray(x[i1], dtype=np.float32) * w


def frames_at_30(n, fps):
    """Pose frames after PianoPose's resampling of a whole clip: int(n / fps * 30)."""
    return n if fps == FPS else int(n / fps * FPS)


def valid_of(lab):
    """Valid mask from an interpolated [valid, ...] column, as PianoPose's `== 1` test."""
    return lab[..., 0] > 0.999


# ---------------------------------------------------------------- model

def init_biased_mask(n_head, max_seq_len, period):
    """Copy of PianoMotion10M models/utils.py init_biased_mask (causal mask + periodic ALiBi)."""
    import torch

    def get_slopes(n):
        def p2(n):
            start = 2 ** (-2 ** -(math.log2(n) - 3))
            return [start * start ** i for i in range(n)]
        if math.log2(n).is_integer():
            return p2(n)
        c = 2 ** math.floor(math.log2(n))
        return p2(c) + get_slopes(2 * c)[0::2][:n - c]

    slopes = torch.Tensor(get_slopes(n_head))
    bias = torch.arange(start=0, end=max_seq_len, step=period).unsqueeze(1).repeat(1, period).view(-1) // period
    bias = -torch.flip(bias, dims=[0])
    alibi = torch.zeros(max_seq_len, max_seq_len)
    for i in range(max_seq_len):
        alibi[i, :i + 1] = bias[-(i + 1):]
    alibi = slopes.unsqueeze(1).unsqueeze(1) * alibi.unsqueeze(0)
    mask = (torch.triu(torch.ones(max_seq_len, max_seq_len)) == 1).transpose(0, 1)
    mask = mask.float().masked_fill(mask == 0, float("-inf")).masked_fill(mask == 1, float(0.0))
    return mask.unsqueeze(0) + alibi


def build_model(cfg):
    import torch
    import torch.nn as nn

    class WristNet(nn.Module):
        """Piano2Posi's transformer branch on cached features. Parameter names match Piano2Posi.

        tgt_mask: Piano2Posi uses its causal ALiBi mask only when the batch size is 1, i.e. it
        trains without it and predicts with it. mask='upstream' reproduces that, 'none' never
        uses it, 'alibi' always uses it.
        """

        def __init__(self, cfg):
            super().__init__()
            d = cfg["feature_dim"]
            self.cfg = cfg
            self.audio_feature_map_cont = nn.Linear(cfg["in_dim"], d)
            self.pos_feature_map = nn.Linear(6, 512)            # unused, kept for key parity
            dec = nn.TransformerDecoderLayer(d_model=d, nhead=4, dim_feedforward=d, batch_first=True)
            self.transformer_decoder = nn.TransformerDecoder(dec, num_layers=cfg["num_layer"])
            enc = nn.TransformerEncoderLayer(d_model=d, nhead=4, batch_first=True)
            self.transformer_encoder = nn.TransformerEncoder(enc, num_layers=cfg["num_layer"])
            self.bs_map_r = nn.Sequential(nn.Linear(d, 128), nn.Linear(128, 6), nn.Tanh())
            if cfg.get("extra_dim", 0):
                self.extra_map = nn.Linear(cfg["extra_dim"], d)
            self._alibi = None

        def alibi(self, T, device):
            if self._alibi is None:
                self._alibi = init_biased_mask(4, self.cfg.get("max_seq_len", 5000), self.cfg.get("period", 30))
            return self._alibi[:, :T, :T].to(device)

        def forward(self, feat, extra=None, mask=None):
            B, T, _ = feat.shape
            if self.cfg.get("no_audio"):
                h = 0 * self.audio_feature_map_cont(feat)
            else:
                h = self.audio_feature_map_cont(feat)
            if extra is not None and hasattr(self, "extra_map"):
                h = h + self.extra_map(extra)
            mode = mask or self.cfg.get("mask", "upstream")
            use = mode == "alibi" or (mode == "upstream" and B == 1)
            tgt = self.alibi(T, feat.device).repeat(B, 1, 1) if use else None
            mem = ~torch.eye(T, dtype=torch.bool, device=feat.device)   # enc_dec_mask: own frame only
            out = self.transformer_decoder(h, self.transformer_encoder(h), tgt_mask=tgt, memory_mask=mem)
            return self.bs_map_r(out)

    return WristNet(cfg)


# ---------------------------------------------------------------- losses (normalised units)

def losses(pred, right, left, cfg):
    """pred (B, T, 6); right/left (B, T, 4) [valid, x, y, z] already divided by SCALE.
    Returns dict of scalar tensors. Matches Piano2Posi's loss when vel_mask=0, amp_w=0, l1."""
    import torch
    import torch.nn.functional as F

    func = F.l1_loss if cfg.get("loss", "l1") == "l1" else F.mse_loss
    gt = torch.cat([right[..., 1:4], left[..., 1:4]], -1)                    # (B, T, 6)
    vr, vl = right[..., 0] == 1, left[..., 0] == 1
    m = torch.cat([vr[..., None].expand(-1, -1, 3), vl[..., None].expand(-1, -1, 3)], -1)
    # position: mean over valid (frame, coordinate) entries of both hands
    rec = func(pred[m], gt[m]) if m.any() else pred.sum() * 0
    dv_p = pred[:, 1:] - pred[:, :-1]
    dv_g = gt[:, 1:] - gt[:, :-1]
    if cfg.get("vel_mask", 0):
        mv = m[:, 1:] & m[:, :-1]
        vel = func(dv_p[mv], dv_g[mv]) if mv.any() else pred.sum() * 0
    else:                                  # upstream: every frame, also undetected hands
        vel = func(dv_p, dv_g)
    out = {"rec": rec, "vel": vel}
    if cfg.get("amp_w", 0):
        # motion amount: within-window std of each hand's x and y, prediction vs reference
        mf = m.float()[..., [0, 1, 3, 4]]
        p, g = pred[..., [0, 1, 3, 4]], gt[..., [0, 1, 3, 4]]
        n = mf.sum(1).clamp(min=1)
        mp = (p * mf).sum(1) / n
        mg = (g * mf).sum(1) / n
        sp = (((p - mp[:, None]) ** 2 * mf).sum(1) / n + 1e-8).sqrt()
        sg = (((g - mg[:, None]) ** 2 * mf).sum(1) / n + 1e-8).sqrt()
        ok = (n >= 30).float()
        out["amp"] = ((sp - sg).abs() * ok).sum() / ok.sum().clamp(min=1)
    total = cfg.get("w_rec", 1.0) * rec + cfg.get("w_vel", 1.0) * vel
    if "amp" in out:
        total = total + cfg["amp_w"] * out["amp"]
    out["total"] = total
    return out


# ---------------------------------------------------------------- metrics (metres)

def wrist_metrics(pred, gt, valid):
    """Per-clip, per-hand metrics of an (T, 3) wrist trajectory against the reference, valid frames.
    Returns None when fewer than 30 valid frames."""
    v = valid.astype(bool)
    if v.sum() < 30:
        return None
    p, g = pred[v, :2].astype(np.float64), gt[v, :2].astype(np.float64)
    err = np.linalg.norm(p - g, axis=1)
    pc, gc = p - p.mean(0), g - g.mean(0)
    sp, sg = p.std(0), g.std(0)
    corr = [float(np.corrcoef(p[:, k], g[:, k])[0, 1]) if sp[k] > 1e-9 and sg[k] > 1e-9 else 0.0
            for k in range(2)]
    both = v[1:] & v[:-1]
    vp = np.linalg.norm(np.diff(pred[:, :2], axis=0)[both], axis=1)
    vg = np.linalg.norm(np.diff(gt[:, :2], axis=0)[both], axis=1)
    return {
        "frames": int(v.sum()),
        "xy_cm": float(err.mean() * 100),                                   # standard wrist error
        "offset_cm": float(np.linalg.norm(p.mean(0) - g.mean(0)) * 100),    # clip-mean error
        "motion_cm": float(np.linalg.norm(pc - gc, axis=1).mean() * 100),   # error after removing means
        "still_motion_cm": float(np.linalg.norm(gc, axis=1).mean() * 100),  # same for a constant
        "std_x_mm": float(sp[0] * 1000), "std_y_mm": float(sp[1] * 1000),
        "ref_std_x_mm": float(sg[0] * 1000), "ref_std_y_mm": float(sg[1] * 1000),
        "corr_x": corr[0], "corr_y": corr[1],
        "speed_mm": float(vp.mean() * 1000) if both.any() else float("nan"),
        "ref_speed_mm": float(vg.mean() * 1000) if both.any() else float("nan"),
    }
