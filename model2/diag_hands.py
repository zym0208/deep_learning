"""Per-clip, per-hand rotation diagnostics for Model 2 runs (numpy only, no MANO, no GPU).

Why: the matched comparison found HCAA 2.7 mm worse than the Self control on root-relative MPJPE
while finger rotation was slightly better, which points at the wrist's global orientation (pose
channels 0:3). The project evaluation looks at the right hand only. This script measures the
global orientation directly, for both hands, plus three checks of how the hands interact:

  glob_deg     geodesic error of the global (wrist) orientation, degrees
  fingers_deg  mean geodesic error over the 15 finger joints (= eval_metrics rot_fingers_deg)
  rot_all_deg  mean over all 16 joints (= eval_metrics rot_all_deg)
  off_deg / resid_deg   wrist-orientation error split into the clip's mean error rotation
               (a constant offset over the clip, |mean_t e_t| with e_t = log(Rgt^T Rpred) in
               degrees, in the GT wrist frame) and the remaining frame-to-frame error
               (mean_t |e_t - mean e|); ex, ey, ez = that mean error vector (a systematic tilt
               shared by many clips shows up in the frame-weighted mean of ex, ey, ez)
  jit_pred / jit_gt   mean frame-to-frame change of the global orientation (deg/frame)
  gap_pred / gap_gt   angle between the right and the left hand's global orientation in the
               same frame (both hands valid). Pose data store the left hand mirrored into the
               right-hand frame, so the two are directly comparable (GT gap ~24 deg).
               gap_pred < gap_gt means the model makes the two hands more alike than they are.
  copy_deg     angle between this hand's PREDICTED orientation and the OTHER hand's GT
               orientation. If cross-hand attention copies the other hand, copy_deg - glob_deg
               shrinks compared with the control (own_both_deg = glob_deg on the same both-valid frames).
               This difference also shrinks with plain noise, so the main copying measure is
  copy_beta    least-squares coefficient of the prediction error along the direction from the
               hand's GT orientation to the other hand's GT orientation (0 = no pull, 1 = copy).
               A model that regresses toward the average hand pose also gets beta > 0 (both
               hands sit near that average), so read it RELATIVE to the self control, which has
               no path between the hands. (S2C pretrained on 28 local clips: 0.19 right, 0.33 left.)

Input: one folder per run with <clip>_s2c.npz predictions and the matching <clip>_gt.npz
(cache_predictions_m2.py format; any folder with the same GT works, use --gt_dir to share one).

    python diag_hands.py --gt_dir shared_yumin/cache_8020 \
        --run cross 0 shared_yumin/cache_m2_hcaa --run self 0 playing_eval.../predictions \
        --run baseline 0 shared_yumin/cache_m2 --out diag_hands.csv

Writes one row per (run, clip, hand); summarise with seed_summary.py.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

COLS = ["frames", "glob_deg", "fingers_deg", "rot_all_deg", "off_deg", "resid_deg", "ex", "ey", "ez",
        "jit_pred", "jit_gt",
        "both_frames", "gap_pred", "gap_gt", "copy_deg", "own_both_deg", "copy_beta"]


def rodrigues(aa):
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    k = aa / np.maximum(theta, 1e-8)
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    z = np.zeros_like(kx)
    K = np.stack([z, -kz, ky, kz, z, -kx, -ky, kx, z], -1).reshape(aa.shape[:-1] + (3, 3))
    th = theta[..., None]
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def geodesic_deg(a, b):
    R = np.swapaxes(rodrigues(a), -1, -2) @ rodrigues(b)
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def log_rot(R):
    """rotation matrices (..., 3, 3) -> axis-angle vectors (..., 3) (angles < 180 deg)"""
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    th = np.arccos(c)
    w = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.sin(th)
    f = np.where(s > 1e-6, th / np.maximum(2 * s, 1e-12), 0.5)
    return w * f[..., None]


def copy_beta(p, g, go):
    """Least-squares pull of the prediction toward the other hand, in the GT hand's frame:
    e = log(Rg^T Rp) (prediction error), d = log(Rg^T Rgo) (direction to the other hand's GT),
    beta = sum(e.d) / sum(d.d). 0 = no systematic pull (random error is orthogonal on average),
    1 = the prediction equals the other hand's orientation."""
    Rg_t = np.swapaxes(rodrigues(g), -1, -2)
    e = log_rot(Rg_t @ rodrigues(p))
    d = log_rot(Rg_t @ rodrigues(go))
    return float((e * d).sum() / max((d * d).sum(), 1e-12))


def clip_rows(pred, gt):
    T = min(len(pred["right_pose"]), len(gt["right_pose"]))
    pose = {s: (pred[f"{s}_pose"][:T].reshape(T, 16, 3), gt[f"{s}_pose"][:T].reshape(T, 16, 3))
            for s in ("right", "left")}
    valid = {s: (gt[f"valid_{s}"][:T].ravel() > .5) if f"valid_{s}" in gt.files else np.ones(T, bool)
             for s in ("right", "left")}
    both = valid["right"] & valid["left"]
    rows = {}
    for s, o in (("right", "left"), ("left", "right")):
        p, g = pose[s]
        v = valid[s]
        if not v.any():
            continue
        ang = geodesic_deg(p[v], g[v])
        r = dict(frames=int(v.sum()), glob_deg=ang[:, 0].mean(), fingers_deg=ang[:, 1:].mean(),
                 rot_all_deg=ang.mean())
        # split the wrist-orientation error into a clip-level offset and the rest
        e = np.degrees(log_rot(np.swapaxes(rodrigues(g[v, 0]), -1, -2) @ rodrigues(p[v, 0])))
        m = e.mean(0)
        r.update(off_deg=float(np.linalg.norm(m)), resid_deg=float(np.linalg.norm(e - m, axis=1).mean()),
                 ex=float(m[0]), ey=float(m[1]), ez=float(m[2]))
        # orientation change between consecutive frames that are both valid
        vv = v[1:] & v[:-1]
        r["jit_pred"] = geodesic_deg(p[1:, 0][vv], p[:-1, 0][vv]).mean() if vv.any() else np.nan
        r["jit_gt"] = geodesic_deg(g[1:, 0][vv], g[:-1, 0][vv]).mean() if vv.any() else np.nan
        r["both_frames"] = int(both.sum())
        if both.any():
            po, go = pose[o]
            r["gap_pred"] = geodesic_deg(p[both, 0], po[both, 0]).mean()
            r["gap_gt"] = geodesic_deg(g[both, 0], go[both, 0]).mean()
            r["copy_deg"] = geodesic_deg(p[both, 0], go[both, 0]).mean()
            r["own_both_deg"] = geodesic_deg(p[both, 0], g[both, 0]).mean()
            r["copy_beta"] = copy_beta(p[both, 0], g[both, 0], go[both, 0])
        else:
            r.update(gap_pred=np.nan, gap_gt=np.nan, copy_deg=np.nan, own_both_deg=np.nan, copy_beta=np.nan)
        rows[s] = r
    return rows


def clips_of(d):
    sp = Path(d, "splits.json")
    if sp.exists():
        return [c["clip"] for c in json.load(open(sp))["test"]]
    return sorted(f[:-len("_s2c.npz")] for f in os.listdir(d) if f.endswith("_s2c.npz"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=3, action="append", metavar=("VARIANT", "SEED", "DIR"), required=True)
    ap.add_argument("--gt_dir", default=None, help="folder with <clip>_gt.npz (default: each run's own)")
    ap.add_argument("--out", default="diag_hands.csv")
    a = ap.parse_args()

    ref_clips = None
    out = []
    for variant, seed, d in a.run:
        clips = clips_of(d)
        if ref_clips is None:
            ref_clips = clips
        elif set(clips) != set(ref_clips):
            raise SystemExit(f"{d}: clip set differs from the first run ({len(clips)} vs {len(ref_clips)})")
        for c in clips:
            pred = np.load(Path(d, c + "_s2c.npz"))
            gt = np.load(Path(a.gt_dir or d, c + "_gt.npz"))
            for hand, r in clip_rows(pred, gt).items():
                out.append(dict(variant=variant, seed=seed, clip=c, hand=hand, **r))
        print(f"{variant} seed {seed}: {len(clips)} clips from {d}", flush=True)

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, ["variant", "seed", "clip", "hand"] + COLS)
        w.writeheader()
        for r in out:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    print("wrote", len(out), "rows to", a.out)

    # quick frame-weighted look (the proper statistics are in diag_summary.py)
    for hand in ("right", "left"):
        print(f"\n{hand} hand  (frame-weighted means)")
        print(f"{'run':18s}" + "".join(f"{c:>13s}" for c in COLS[1:]))
        for variant, seed, _ in a.run:
            rs = [r for r in out if r["variant"] == variant and r["seed"] == seed and r["hand"] == hand]
            line = f"{variant + ' s' + seed:18s}"
            for c in COLS[1:]:
                wk = "both_frames" if c in ("gap_pred", "gap_gt", "copy_deg", "own_both_deg", "copy_beta") else "frames"
                x = np.array([r[c] for r in rs], float)
                w = np.array([r[wk] for r in rs], float)
                ok = np.isfinite(x) & (w > 0)
                line += f"{np.average(x[ok], weights=w[ok]) if ok.any() else np.nan:13.3f}"
            print(line)


if __name__ == "__main__":
    main()
