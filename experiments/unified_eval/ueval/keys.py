"""Key-press metric and its sensitivity analysis.

Method (unchanged from refiner/keypress.py, which it imports): the keyboard is a line in the image
plane fitted to the GROUND-TRUTH fingertips at the MIDI onsets; a system "hits" an onset when one
of its 10 fingertips lies within `tol` white-key widths of the played key's centre, measured along
the keyboard. This is fingertip proximity, not verified contact.

What this module adds for the report:
  * tolerance sweep            tol in TOLS (key widths)
  * onset time window          nearest fingertip over frames f-w..f+w, w in WINDOWS (30 fps)
  * calibration perturbation   keyboard shifted by +-0.25 / +-0.5 keys, scaled by 0.95 / 1.05
  * cross-fitted keyboard      fit on one half of the clip (in time), score the other half and
                               vice versa: removes the advantage the ground truth gets from being
                               the data the keyboard was fitted to
  * timing lift                the same onsets scored 0.5 s and 1 s away from the onset (mean of the
                               frames before and after); a hand that is merely near the played keys
                               scores the same at and away from the onset, so hit(onset) - hit(away)
                               measures timing, which the plain hit rate does not
  * matched onsets             every system is scored on the same onsets: a hand's fingertips
                               count only on frames where the video tracker found that hand
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from refiner.keypress import WHITE_KEY_MM, fit_keyboard, image_plane, key_coord, onsets  # noqa: E402

TOLS = (0.25, 0.5, 0.75, 1.0, 1.5)
WINDOWS = (0, 2, 4)          # frames: 0, +-67 ms, +-133 ms
MAIN_TOL, MAIN_WINDOW = 0.5, 0
PERTURB = {"shift-0.5": (-0.5, 1.0), "shift-0.25": (-0.25, 1.0), "shift+0.25": (0.25, 1.0),
           "shift+0.5": (0.5, 1.0), "scale0.95": (0.0, 0.95), "scale1.05": (0.0, 1.05)}
FPS = 30.0
OFFSETS = (15, 30)          # frames: 0.5 s and 1 s away from the onset, for the timing lift


def tips2d(clip, kin, gt_valid):
    """(T, 10, 2) image-plane fingertips, right then left; NaN where the GT hand is invalid."""
    out = []
    for hand in ("right", "left"):
        t = kin.tips(np.asarray(clip[f"{hand}_pose"], float), np.asarray(clip[f"{hand}_trans"], float),
                     left=hand == "left")
        t[~gt_valid[hand]] = np.nan
        out.append(t)
    return image_plane(np.concatenate(out, 1))


def _along(cands, centre, v):
    """distance along the keyboard (key widths) of every candidate fingertip to the key centre."""
    step = np.linalg.norm(v)
    d = np.abs((cands - centre[..., None, :]) @ (v / step)) / step
    return np.where(np.isnan(d), np.inf, d)


def onset_distances(tips, pitch, frame, kb, window=0, shift=0.0, scale=1.0):
    """Per onset: min over the window and the 10 fingertips of the along-keyboard distance."""
    o, v = kb["o"], kb["v"]
    if scale != 1.0:                      # scale about the median played key
        um = np.median(key_coord(pitch))
        o = o + um * v * (1 - scale)
        v = v * scale
    o = o + shift * v
    centre = o + key_coord(pitch)[:, None] * v                    # (N, 2)
    T = len(tips)
    best = np.full(len(pitch), np.inf)
    for dt in range(-window, window + 1):
        f = np.clip(frame + dt, 0, T - 1)
        best = np.minimum(best, _along(tips[f], centre, v).min(1))
    return best


def _subset(notes, lo, hi):
    return [n for n in notes if lo <= n["on"] < hi]


def clip_keys(gt, systems, notes, kin, duration=8.0):
    """Score every system on one clip.

    gt: GT clip dict; systems: {name: clip dict} (include the GT itself as a 'reference');
    returns (info, rows) where rows are dicts(system, variant, window, tol, hit, dist_mm, n)."""
    valid = {h: np.asarray(gt[f"valid_{h}"]).reshape(-1) > 0.5 for h in ("right", "left")}
    gtips = tips2d(gt, kin, valid)
    kb = fit_keyboard(gtips, notes, FPS)
    if kb is None:
        return None, []
    pitch, frame = onsets(notes, FPS, len(gtips))
    keep = valid["right"][frame] | valid["left"][frame]
    pitch, frame = pitch[keep], frame[keep]
    info = {"kb_rms_keys": kb["rms_keys"], "n_onsets": int(len(pitch))}
    if len(pitch) == 0:
        return info, []
    # cross-fitted keyboards: first half fitted -> score second half, and the reverse
    half = duration / 2
    kb_a, kb_b = fit_keyboard(gtips, _subset(notes, 0, half), FPS), fit_keyboard(gtips, _subset(notes, half, 1e9), FPS)
    first = frame < half * FPS
    info["crossfit_ok"] = kb_a is not None and kb_b is not None

    rows = []
    for name, clip in systems.items():
        tips = gtips if clip is gt else tips2d(clip, kin, valid)
        for w in WINDOWS:
            d = onset_distances(tips, pitch, frame, kb, w)
            for tol in TOLS:
                rows.append(dict(system=name, variant="main", window=w, tol=tol,
                                 hit=float((d < tol).mean()), n=int(len(d)),
                                 dist_mm=float(np.mean(np.minimum(d, 3.0)) * WHITE_KEY_MM)))
        for off in OFFSETS:
            T = len(tips)
            ok = (frame - off >= 0) & (frame + off < T)
            fm, fp = np.clip(frame - off, 0, T - 1), np.clip(frame + off, 0, T - 1)
            for h in ("right", "left"):        # same hands visible at and away from the onset
                v = valid[h]
                ok &= (v[frame] == v[fm]) & (v[frame] == v[fp])
            if ok.any():
                d1 = onset_distances(tips, pitch[ok], frame[ok] - off, kb, MAIN_WINDOW)
                d2 = onset_distances(tips, pitch[ok], frame[ok] + off, kb, MAIN_WINDOW)
                d0 = onset_distances(tips, pitch[ok], frame[ok], kb, MAIN_WINDOW)
                rows.append(dict(system=name, variant=f"away{off}", window=MAIN_WINDOW, tol=MAIN_TOL,
                                 hit=float(((d1 < MAIN_TOL).mean() + (d2 < MAIN_TOL).mean()) / 2), n=int(ok.sum()),
                                 dist_mm=np.nan))
                rows.append(dict(system=name, variant=f"at{off}", window=MAIN_WINDOW, tol=MAIN_TOL,
                                 hit=float((d0 < MAIN_TOL).mean()), n=int(ok.sum()), dist_mm=np.nan))
        for var, (sh, sc) in PERTURB.items():
            d = onset_distances(tips, pitch, frame, kb, MAIN_WINDOW, sh, sc)
            rows.append(dict(system=name, variant=var, window=MAIN_WINDOW, tol=MAIN_TOL,
                             hit=float((d < MAIN_TOL).mean()), n=int(len(d)),
                             dist_mm=float(np.mean(np.minimum(d, 3.0)) * WHITE_KEY_MM)))
        if info["crossfit_ok"]:
            d = np.empty(len(pitch))
            d[~first] = onset_distances(tips, pitch[~first], frame[~first], kb_a, MAIN_WINDOW)
            d[first] = onset_distances(tips, pitch[first], frame[first], kb_b, MAIN_WINDOW)
            rows.append(dict(system=name, variant="crossfit", window=MAIN_WINDOW, tol=MAIN_TOL,
                             hit=float((d < MAIN_TOL).mean()), n=int(len(d)),
                             dist_mm=float(np.mean(np.minimum(d, 3.0)) * WHITE_KEY_MM)))
    return info, rows
