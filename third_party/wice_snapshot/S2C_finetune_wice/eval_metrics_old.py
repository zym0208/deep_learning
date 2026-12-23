"""Compare predicted right-hand motion with ground truth (PianoMotion10M / S2C format).

Reads pairs  <clip><pred_suffix>  and  <clip>_gt.npz  from --dir
(format written by cache_predictions.py: right_pose = MANO axis-angle in radians (T, 48),
right_trans = wrist position (T, 3), valid_right = 1 for frames with a detected hand).

Metrics (right hand, valid frames only):
  rot_all_deg     mean joint rotation error over all 16 MANO joints (geodesic angle, degrees)
  rot_fingers_deg same, 15 finger joints only (no global wrist rotation)
  wrist_xy_cm     wrist position error in the x-y plane (cm, assumes trans is in meters)
  wrist_3d_cm     wrist position error in 3D (cm)
  jerk_pred/gt    mean |3rd derivative| of joint angles (rad/s^3): lower = smoother

Usage:
  python eval_metrics.py --dir cache --pred_suffix _s2c.npz --split test --name S2C_pretrained
"""
import argparse, glob, json, os
import numpy as np


def rodrigues(aa):
    """axis-angle (..., 3) -> rotation matrix (..., 3, 3)"""
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    k = aa / np.maximum(theta, 1e-8)
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    zero = np.zeros_like(kx)
    K = np.stack([zero, -kz, ky, kz, zero, -kx, -ky, kx, zero], -1).reshape(aa.shape[:-1] + (3, 3))
    th = theta[..., None]
    I = np.broadcast_to(np.eye(3), K.shape)
    return I + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def geodesic_deg(aa_pred, aa_gt):
    """per-joint rotation difference in degrees, inputs (T, J, 3)"""
    R = np.swapaxes(rodrigues(aa_pred), -1, -2) @ rodrigues(aa_gt)
    cos = (np.trace(R, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def jerk(pose, fps):
    if len(pose) < 4:
        return np.nan
    return np.abs(np.diff(pose, n=3, axis=0)).mean() * fps ** 3


def eval_clip(pred_file, gt_file):
    p, g = np.load(pred_file), np.load(gt_file)
    T = min(len(p['right_pose']), len(g['right_pose']))
    pp, gp = p['right_pose'][:T].reshape(T, -1, 3), g['right_pose'][:T].reshape(T, -1, 3)
    pt, gt = p['right_trans'][:T], g['right_trans'][:T]
    valid = g['valid_right'][:T].astype(bool) if 'valid_right' in g.files else np.ones(T, bool)
    if valid.sum() == 0:
        return None
    fps = float(g['fps']) if 'fps' in g.files else 30.0
    ang = geodesic_deg(pp[valid], gp[valid])          # (Tv, J)
    d = (pt - gt)[valid]
    return {
        'frames': int(valid.sum()),
        'rot_all_deg': ang.mean(),
        'rot_fingers_deg': ang[:, 1:].mean(),
        'wrist_xy_cm': np.linalg.norm(d[:, :2], axis=-1).mean() * 100,
        'wrist_3d_cm': np.linalg.norm(d, axis=-1).mean() * 100,
        'jerk_pred': jerk(pp.reshape(T, -1), fps),
        'jerk_gt': jerk(gp.reshape(T, -1), fps),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='cache')
    ap.add_argument('--pred_suffix', default='_s2c.npz')
    ap.add_argument('--split', default='all', help='train / val / test / all (uses splits.json)')
    ap.add_argument('--name', default='model')
    ap.add_argument('--out', default='results.csv', help='appends one summary row')
    a = ap.parse_args()

    clips = sorted(os.path.basename(f)[:-len(a.pred_suffix)]
                   for f in glob.glob(os.path.join(a.dir, '*' + a.pred_suffix)))
    sp = os.path.join(a.dir, 'splits.json')
    if a.split != 'all' and os.path.exists(sp):
        keep = {c['clip'] if isinstance(c, dict) else c for c in json.load(open(sp))[a.split]}
        clips = [c for c in clips if c in keep]

    rows = []
    for c in clips:
        gt_file = os.path.join(a.dir, c + '_gt.npz')
        if not os.path.exists(gt_file):
            print('no ground truth for', c); continue
        r = eval_clip(os.path.join(a.dir, c + a.pred_suffix), gt_file)
        if r is None:
            print('no valid frames in', c); continue
        rows.append(r)
        print(f"{c}: rot {r['rot_all_deg']:.2f} deg | fingers {r['rot_fingers_deg']:.2f} deg | "
              f"wrist xy {r['wrist_xy_cm']:.2f} cm")

    if not rows:
        print('no clips evaluated'); return
    keys = [k for k in rows[0] if k != 'frames']
    w = np.array([r['frames'] for r in rows], float)
    mean = {k: np.average([r[k] for r in rows], weights=w) for k in keys}
    print(f"\n=== {a.name} | split={a.split} | {len(rows)} clips, {int(w.sum())} valid frames ===")
    for k in keys:
        print(f"{k:16s} {mean[k]:10.3f}")

    new = not os.path.exists(a.out)
    with open(a.out, 'a') as f:
        if new:
            f.write('name,split,clips,frames,' + ','.join(keys) + '\n')
        f.write(f"{a.name},{a.split},{len(rows)},{int(w.sum())}," +
                ','.join(f'{mean[k]:.4f}' for k in keys) + '\n')
    print('summary appended to', a.out)


if __name__ == '__main__':
    main()
