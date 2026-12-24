"""Run cache_predictions_m2.py with the stage 1 wrist replaced by the video's own wrist track
(oracle guide). Upper bound for what a better stage 1 can do for stage 2, with stage 2 unchanged.

Frames where the tracker lost a hand are filled by linear interpolation between detected frames
(held at the ends); a hand never detected in the clip keeps the stage 1 prediction.
The written right/left_trans are then the reference track itself, so judge this run on the hand
pose and key metrics (and fingertip-level key hits), not on wrist error.

Run from the PianoMotion10M folder, same arguments as cache_predictions_m2.py:
  python /path/experiments/wrist/guide_oracle.py cache_predictions_m2.py --exp_path ... --out ...
"""
import os
import runpy
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
if os.environ.get("WRIST_CQT"):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import posi_cqt
    posi_cqt.apply()
import datasets.PianoPose as pp            # noqa: E402
import models.denoise_diffusion as dd      # noqa: E402

STASH = {}
_get = pp.PianoPose.__getitem__


def getitem(self, item, return_param=False):
    out = _get(self, item, return_param)
    batch = out[0] if return_param else out
    STASH["right"], STASH["left"] = np.asarray(batch["right"]), np.asarray(batch["left"])
    return out


def fill(track):
    """(T, 4+) [valid, x, y, z, ...] -> (T, 3) positions with gaps interpolated, or None."""
    v = track[:, 0] > 0.999
    if not v.any():
        return None
    t = np.arange(len(track))
    return np.stack([np.interp(t, t[v], track[v, k]) for k in (1, 2, 3)], 1)


def sample(self, audio, n, batch_size=16):
    seq_length, channels = self.seq_length, self.channels
    sample_fn = self.p_sample_loop if not self.is_ddim_sampling else self.ddim_sample
    with torch.no_grad():
        guide, cond = self.piano2posi(audio, n, return_hidden=True)
    scale = np.array([1.5, 1.5, 25.0])
    g = guide.clone()
    for h, sl in (("right", slice(0, 3)), ("left", slice(3, 6))):
        f = fill(STASH[h][:n])
        if f is not None:
            g[0, :, sl] = torch.as_tensor(f / scale, dtype=g.dtype, device=g.device)
    guide = g.permute(0, 2, 1)
    cond = cond.permute(0, 2, 1)
    return sample_fn((batch_size, channels, seq_length), cond, guide), guide


pp.PianoPose.__getitem__ = getitem
dd.GaussianDiffusion1D_piano2pose.sample = sample
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
