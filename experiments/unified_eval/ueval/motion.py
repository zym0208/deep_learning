"""Per-clip motion metrics for one hand.

Inputs follow the cache format of cache_predictions*.py:
  <hand>_pose  (T, 48) MANO axis-angle in radians, fingers relative to hands_mean
  <hand>_trans (T, 3)  wrist translation in metres (camera space; z is noisy, see report)
  valid_<hand> (T,)    1 where the video tracker found the hand (ground truth only)

Accuracy (lower is better, valid frames only)
  rot_all_deg        mean geodesic angle over the 16 joint rotations
  rot_fingers_deg    same over the 15 finger joints
  rot_global_deg     global wrist orientation only
  wrist_xy_cm        |wrist_xy pred - gt|, the paper's PD in cm
  wrist_3d_cm        3-D version (z is unreliable in the labels)
  mpjpe_rr_mm        root-relative joint error, MANO skeleton (needs kinematics)
  mpjpe_mm           absolute joint error incl. translation (needs kinematics)
  wrist_vel_err_cms  |v_pred - v_gt| of the wrist in x-y, consecutive valid frames

Distribution / smoothness
  fgd_paper          PianoMotion10M Frechet distance of the clip's 48-d pose frames, ALL frames
                     (their eval.py ignores validity; kept for comparison with the paper)
  fgd_valid          same on valid frames only
  smooth_paper       PianoMotion10M 'Smooth' exactly as their models/evaluate.py computes it
  jerk_ratio         mean |3rd difference| of pose, pred / gt (1 = as smooth as the video)

Movement amplitude (the 'wrist barely moves' problem; values for pred and gt)
  wrist_sd_xy_mm     sqrt(var x + var y) of the wrist over the clip
  wrist_speed_cms    mean wrist x-y speed
  finger_speed_degs  mean angular speed of the 15 finger joints
  tip_speed_cms      mean fingertip speed relative to the wrist (needs tips)
  *_ratio            pred / gt; 1 = as much motion as the video
"""
from __future__ import annotations

import numpy as np

from .kinematics import Kinematics, geodesic_deg, rodrigues


def fid_frames(real, fake):
    """Frechet distance between two sets of frames (N, D) (PianoMotion10M models/evaluate.py fid)."""
    real, fake = np.asarray(real, float), np.asarray(fake, float)
    n = len(real)
    if n < 2 or len(fake) != n:
        return np.nan
    mr, mf = real.mean(0), fake.mean(0)
    cr = (real.T @ real - n * np.outer(mr, mr)) / (n - 1)
    cf = (fake.T @ fake - n * np.outer(mf, mf)) / (n - 1)
    c = np.sqrt(np.linalg.eigvals(cf @ cr).astype(complex)).real.sum()
    return float(((mf - mr) ** 2).sum() + np.trace(cf) + np.trace(cr) - 2 * c)


def _acc_paper(x):
    # verbatim from PianoMotion10M models/evaluate.py acceleration(): note it subtracts the LAST
    # frame rather than the previous one, so it is not a true acceleration. Reported only so our
    # numbers can be put next to the paper's Table 3.
    movement = x[:-1] - x[-1:]
    speed = np.sqrt((movement ** 2).sum(1))
    return np.mean(speed[:-1] - speed[-1:])


def smooth_paper(real, fake):
    return float(np.mean(np.abs(_acc_paper(fake) - _acc_paper(real))))


def _pair_mask(valid):
    return valid[1:] & valid[:-1]


def _speed(x, valid, fps):
    """Mean |x_t+1 - x_t| * fps over consecutive valid pairs; x (T, ...) -> scalar."""
    m = _pair_mask(valid)
    if not m.any():
        return np.nan
    d = np.linalg.norm((x[1:] - x[:-1])[m].reshape(m.sum(), -1, x.shape[-1]), axis=-1)
    return float(d.mean() * fps)


def _jerk(pose, valid):
    m = valid[3:] & valid[2:-1] & valid[1:-2] & valid[:-3]
    if not m.any():
        return np.nan
    return float(np.abs(np.diff(pose, n=3, axis=0)[m]).mean())


def hand_metrics(pred, gt, hand="right", kin: Kinematics | None = None, fps=30.0):
    T = min(len(pred[f"{hand}_pose"]), len(gt[f"{hand}_pose"]))
    pp = np.asarray(pred[f"{hand}_pose"][:T], float).reshape(T, 48)
    gp = np.asarray(gt[f"{hand}_pose"][:T], float).reshape(T, 48)
    pt = np.asarray(pred[f"{hand}_trans"][:T], float)
    gt_t = np.asarray(gt[f"{hand}_trans"][:T], float)
    key = f"valid_{hand}"
    valid = (np.asarray(gt[key]).reshape(-1)[:T] > 0.5) if key in gt else np.ones(T, bool)
    if not valid.any():
        return None
    Rp, Rg = rodrigues(pp.reshape(T, 16, 3)), rodrigues(gp.reshape(T, 16, 3))
    ang = geodesic_deg(Rp[valid], Rg[valid])
    d = (pt - gt_t)[valid]
    r = {
        "frames": int(valid.sum()),
        "rot_all_deg": float(ang.mean()),
        "rot_fingers_deg": float(ang[:, 1:].mean()),
        "rot_global_deg": float(ang[:, 0].mean()),
        "wrist_xy_cm": float(np.linalg.norm(d[:, :2], axis=-1).mean() * 100),
        "wrist_3d_cm": float(np.linalg.norm(d, axis=-1).mean() * 100),
    }
    m = _pair_mask(valid)
    if m.any():
        vp, vg = np.diff(pt[:, :2], axis=0)[m] * fps, np.diff(gt_t[:, :2], axis=0)[m] * fps
        r["wrist_vel_err_cms"] = float(np.linalg.norm(vp - vg, axis=-1).mean() * 100)
    else:
        r["wrist_vel_err_cms"] = np.nan

    # distribution / smoothness
    r["fgd_paper"] = fid_frames(gp, pp)
    r["fgd_valid"] = fid_frames(gp[valid], pp[valid])
    r["smooth_paper"] = smooth_paper(gp, pp)
    jp, jg = _jerk(pp, valid), _jerk(gp, valid)
    r["jerk_pred"], r["jerk_gt"] = jp, jg
    r["jerk_ratio"] = jp / jg if jg and np.isfinite(jg) and jg > 0 else np.nan

    # movement amplitude
    for name, t in (("pred", pt), ("gt", gt_t)):
        xy = t[valid, :2]
        r[f"wrist_sd_xy_mm_{name}"] = float(np.sqrt(xy.var(0).sum()) * 1000)
        r[f"wrist_sd_y_mm_{name}"] = float(xy[:, 1].std() * 1000)
        r[f"wrist_speed_cms_{name}"] = _speed(t[:, :2], valid, fps) * 100
    if m.any():
        for name, R in (("pred", Rp), ("gt", Rg)):
            r[f"finger_speed_degs_{name}"] = float(geodesic_deg(R[:-1, 1:], R[1:, 1:])[m].mean() * fps)
    else:
        r["finger_speed_degs_pred"] = r["finger_speed_degs_gt"] = np.nan

    if kin is not None:
        left = hand == "left"
        jp_, jg_ = kin.joints(pp[valid], pt[valid], left), kin.joints(gp[valid], gt_t[valid], left)
        r["mpjpe_rr_mm"] = float(np.linalg.norm((jp_ - jp_[:, :1]) - (jg_ - jg_[:, :1]), axis=-1).mean() * 1000)
        r["mpjpe_mm"] = float(np.linalg.norm(jp_ - jg_, axis=-1).mean() * 1000)
        if kin.has_tips:
            for name, (p_, t_) in (("pred", (pp, pt)), ("gt", (gp, gt_t))):
                tips = kin.tips(p_, t_, left)
                wrist = kin.joints(p_, t_, left)[:, :1]
                r[f"tip_speed_cms_{name}"] = _speed(tips - wrist, valid, fps) * 100

    for base in ("wrist_sd_xy_mm", "wrist_speed_cms", "finger_speed_degs", "tip_speed_cms"):
        a, b = r.get(f"{base}_pred"), r.get(f"{base}_gt")
        if a is not None and b is not None:
            r[f"{base}_ratio"] = a / b if b and np.isfinite(b) and b > 0 else np.nan
    return r


def pooled_fgd(gt_frames, pred_frames):
    """Dataset-level Frechet distance: all valid test frames of a hand pooled (N, 48)."""
    return fid_frames(np.concatenate(gt_frames), np.concatenate(pred_frames))
