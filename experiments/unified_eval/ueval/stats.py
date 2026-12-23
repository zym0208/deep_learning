"""Clip-level bootstrap. One index matrix is shared by every model and metric, so differences
between models are paired (same resampled clips on both sides)."""
from __future__ import annotations

import numpy as np

N_BOOT = 10_000
SEED = 20261223


def boot_index(n_clips, n_boot=N_BOOT, seed=SEED):
    return np.random.default_rng(seed).integers(0, n_clips, size=(n_boot, n_clips))


def wmean(x, w=None):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if w is None:
        return float(x[ok].mean()) if ok.any() else np.nan
    w = np.asarray(w, float)
    return float(np.sum(x[ok] * w[ok]) / np.sum(w[ok])) if ok.any() else np.nan


def boot_stat(x, w, idx):
    """Bootstrap distribution of the (weighted) mean of per-clip values x under index matrix idx.
    NaN clips are dropped inside every resample."""
    x = np.asarray(x, float)
    w = np.ones_like(x) if w is None else np.asarray(w, float)
    ok = np.isfinite(x)
    ws = np.where(ok, w, 0.0)
    xw = np.where(ok, x, 0.0) * ws
    return xw[idx].sum(1) / np.maximum(ws[idx].sum(1), 1e-12)


def ci(x, w, idx, level=0.95):
    b = boot_stat(x, w, idx)
    a = (1 - level) / 2
    return wmean(x, w), float(np.quantile(b, a)), float(np.quantile(b, 1 - a))


def paired(xa, xb, w, idx, level=0.95):
    """mean(a) - mean(b) with a percentile interval and a two-sided bootstrap p-value
    (share of resamples on the other side of zero, doubled)."""
    xa, xb = np.asarray(xa, float), np.asarray(xb, float)
    both = np.isfinite(xa) & np.isfinite(xb)
    xa, xb = np.where(both, xa, np.nan), np.where(both, xb, np.nan)
    d = boot_stat(xa, w, idx) - boot_stat(xb, w, idx)
    est = wmean(xa, w) - wmean(xb, w)
    a = (1 - level) / 2
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return est, float(np.quantile(d, a)), float(np.quantile(d, 1 - a)), float(min(p, 1.0))


def t_interval(values, level=0.95):
    """Mean and t-interval over independent training runs (n >= 2)."""
    from math import sqrt
    v = np.asarray(values, float)
    n = len(v)
    if n < 2:
        return float(v.mean()), np.nan, np.nan
    tq = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}.get(n, 1.96)
    h = tq * v.std(ddof=1) / sqrt(n)
    return float(v.mean()), float(v.mean() - h), float(v.mean() + h)
