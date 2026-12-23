"""Compare predicted right-hand motion with ground truth (PianoMotion10M / S2C format).

Reads pairs  <clip><pred_suffix>  and  <clip>_gt.npz  from --dir
(format written by cache_predictions.py: right_pose = MANO axis-angle in radians (T, 48),
right_trans = wrist position (T, 3), valid_right = 1 for frames with a detected hand).
Clip names look like <video>_seq_XXXX.

Metrics (right hand, valid frames only):
  rot_all_deg     mean joint rotation error over all 16 MANO joints (geodesic angle, degrees)
  rot_fingers_deg same, 15 finger joints only (no global wrist rotation)
  wrist_xy_cm     wrist position error in the x-y plane (cm, assumes trans is in meters)
  wrist_3d_cm     wrist position error in 3D (cm)
  mpjpe_rr_mm     root-relative MPJPE over the 16 MANO joints (mm)   [only with --mano]
  mpjpe_mm        absolute MPJPE incl. wrist translation (mm)         [only with --mano]
  paper_FGD/PD/Smooth  PianoMotion10M Table 3 metrics (right hand), same code as their models/evaluate.py
  jerk_pred/gt    mean |3rd derivative| of joint angles (rad/s^3): lower = smoother

Clip selection:
  --split train/val/test      uses <dir>/splits.json (old S2C cache split)
  --split_file test.txt       keeps clips whose <video> is listed (lines "<up> <video>"),
                              e.g. /scratch/leuven/395/vsc39592/pianomotion_8020/test.txt

Usage:
  python3 eval_metrics.py --dir cache --pred_suffix _s2c.npz \
      --split_file /scratch/leuven/395/vsc39592/pianomotion_8020/test.txt \
      --mano mano/MANO_RIGHT.pkl --name S2C_pretrained
"""
import argparse, glob, json, os, pickle, sys, types
import numpy as np


# ---------------------------------------------------------------- rotations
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


def fgd_paper(real, fake):
    """PianoMotion10M 'FGD' (models/evaluate.py fid): Frechet distance over frames, per clip. (T, D)"""
    n = len(real)
    mr, mf = real.mean(0), fake.mean(0)
    cr = (real.T @ real - n * np.outer(mr, mr)) / (n - 1)
    cf = (fake.T @ fake - n * np.outer(mf, mf)) / (n - 1)
    c = np.sqrt(np.linalg.eigvals(cf @ cr).astype(complex)).real.sum()
    return float(((mf - mr) ** 2).sum() + np.trace(cf) + np.trace(cr) - 2 * c)


def _acc_paper(x):
    # copied as-is from PianoMotion10M models/evaluate.py acceleration()
    movement = x[:-1] - x[-1:]
    speed = np.sqrt((movement ** 2).sum(1))
    return np.mean(speed[:-1] - speed[-1:])


def smooth_paper(real, fake):
    return float(abs(_acc_paper(fake) - _acc_paper(real)))


def jerk(pose, fps):
    if len(pose) < 4:
        return np.nan
    return np.abs(np.diff(pose, n=3, axis=0)).mean() * fps ** 3


# ---------------------------------------------------------------- MANO (numpy only, no torch)
class _Stub:
    """Stand-in for chumpy / scipy.sparse objects when those packages are missing."""
    def __init__(self, *a, **k): pass
    def __setstate__(self, s):
        if isinstance(s, tuple):  # (dict, ...) style states
            s = next((x for x in s if isinstance(x, dict)), {})
        self.__dict__.update(s if isinstance(s, dict) else {})


def _to_dense(x):
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, 'toarray'):
        return x.toarray()
    d = getattr(x, '__dict__', {})
    if 'indptr' in d:  # stubbed scipy sparse matrix
        shape = d.get('_shape', d.get('shape'))
        out = np.zeros(shape)
        data, ind, ptr = d['data'], d['indices'], d['indptr']
        csc = type(x).__name__.startswith('csc')
        for i in range(len(ptr) - 1):
            for j in range(ptr[i], ptr[i + 1]):
                if csc: out[ind[j], i] = data[j]
                else:   out[i, ind[j]] = data[j]
        return out
    for key in ('x', 'r', 'a'):  # stubbed chumpy array
        if key in d:
            return _to_dense(d[key])
    return np.asarray(x)


class _LenientUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):
            if module.startswith(('chumpy', 'scipy')):
                return type(name, (_Stub,), {})
            raise


def load_mano(path):
    """returns (J_template (16,3), parents (16,), hands_mean (45,))"""
    if path.endswith('.npz'):
        m = dict(np.load(path))
    else:
        with open(path, 'rb') as f:
            m = _LenientUnpickler(f, encoding='latin1').load()
    v = _to_dense(m['v_template']).astype(float)
    Jr = _to_dense(m['J_regressor']).astype(float)
    J = Jr @ v                                   # (16, 3)
    kt = np.asarray(m['kintree_table'])
    parents = kt[0].astype(np.int64).copy()
    parents[0] = -1
    hm = _to_dense(m['hands_mean']).reshape(-1) if 'hands_mean' in m else np.zeros(45)
    return J, parents, hm


def mano_joints(pose, trans, J, parents):
    """pose (T,16,3) axis-angle, trans (T,3) -> joints (T,16,3), plain forward kinematics"""
    T = len(pose)
    R = rodrigues(pose)                          # (T,16,3,3)
    G = np.zeros((T, 16, 4, 4)); G[..., 3, 3] = 1
    for i in range(16):
        p = parents[i]
        local = np.zeros((T, 4, 4)); local[:, 3, 3] = 1
        local[:, :3, :3] = R[:, i]
        local[:, :3, 3] = J[i] - (J[p] if p >= 0 else 0)
        G[:, i] = local if p < 0 else G[:, p] @ local
    return G[:, :, :3, 3] + trans[:, None, :]


# ---------------------------------------------------------------- evaluation
def eval_clip(pred_file, gt_file, mano=None, add_hands_mean=False):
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
    r = {
        'frames': int(valid.sum()),
        'rot_all_deg': ang.mean(),
        'rot_fingers_deg': ang[:, 1:].mean(),
        'wrist_xy_cm': np.linalg.norm(d[:, :2], axis=-1).mean() * 100,
        'wrist_3d_cm': np.linalg.norm(d, axis=-1).mean() * 100,
    }
    if mano is not None:
        J, parents, hm = mano
        def fk(pose, trans):
            pose = pose.copy()
            if add_hands_mean:
                pose[:, 1:] += hm.reshape(15, 3)
            return mano_joints(pose, trans, J, parents)
        jp, jg = fk(pp[valid], pt[valid]), fk(gp[valid], gt[valid])
        r['mpjpe_rr_mm'] = np.linalg.norm((jp - jp[:, :1]) - (jg - jg[:, :1]), axis=-1).mean() * 1000
        r['mpjpe_mm'] = np.linalg.norm(jp - jg, axis=-1).mean() * 1000
    # PianoMotion10M paper metrics (Table 3, right hand). PD = wrist_xy in the paper's units (m)
    r['paper_FGD'] = fgd_paper(gp.reshape(T, -1), pp.reshape(T, -1))
    r['paper_PD'] = r['wrist_xy_cm'] / 100
    r['paper_Smooth'] = smooth_paper(gp.reshape(T, -1), pp.reshape(T, -1))
    r['jerk_pred'] = jerk(pp.reshape(T, -1), fps)
    r['jerk_gt'] = jerk(gp.reshape(T, -1), fps)
    return r


def video_of(clip):
    return clip.rsplit('_seq_', 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='cache')
    ap.add_argument('--pred_suffix', default='_s2c.npz')
    ap.add_argument('--split', default='all', help='train / val / test / all (uses splits.json)')
    ap.add_argument('--split_file', default=None, help='txt with lines "<up> <video>" (e.g. 8020 test.txt)')
    ap.add_argument('--mano', default=None, help='MANO_RIGHT.pkl (or .npz) -> adds MPJPE in mm')
    ap.add_argument('--add_hands_mean', action='store_true', help='pose is relative to MANO hands_mean')
    ap.add_argument('--name', default='model')
    ap.add_argument('--out', default='results.csv', help='appends one summary row')
    a = ap.parse_args()

    clips = sorted(os.path.basename(f)[:-len(a.pred_suffix)]
                   for f in glob.glob(os.path.join(a.dir, '*' + a.pred_suffix)))
    split_name = a.split
    if a.split_file:
        vids = {l.split()[-1] for l in open(a.split_file) if l.strip()}
        clips = [c for c in clips if video_of(c) in vids]
        split_name = os.path.basename(os.path.dirname(os.path.abspath(a.split_file))) + '/' + \
                     os.path.splitext(os.path.basename(a.split_file))[0]
    elif a.split != 'all':
        sp = os.path.join(a.dir, 'splits.json')
        keep = {c['clip'] if isinstance(c, dict) else c for c in json.load(open(sp))[a.split]}
        clips = [c for c in clips if c in keep]

    mano = load_mano(a.mano) if a.mano else None

    rows = []
    for c in clips:
        gt_file = os.path.join(a.dir, c + '_gt.npz')
        if not os.path.exists(gt_file):
            print('no ground truth for', c); continue
        r = eval_clip(os.path.join(a.dir, c + a.pred_suffix), gt_file, mano, a.add_hands_mean)
        if r is None:
            print('no valid frames in', c); continue
        rows.append(r)
        extra = f" | mpjpe_rr {r['mpjpe_rr_mm']:.1f} mm" if 'mpjpe_rr_mm' in r else ''
        print(f"{c}: rot {r['rot_all_deg']:.2f} deg | fingers {r['rot_fingers_deg']:.2f} deg | "
              f"wrist xy {r['wrist_xy_cm']:.2f} cm{extra}")

    if not rows:
        print('no clips evaluated'); return
    keys = [k for k in rows[0] if k != 'frames']
    w = np.array([r['frames'] for r in rows], float)
    mean = {k: np.average([r[k] for r in rows], weights=w) for k in keys}
    print(f"\n=== {a.name} | split={split_name} | {len(rows)} clips, "
          f"{len({video_of(c) for c in clips})} videos, {int(w.sum())} valid frames ===")
    for k in keys:
        print(f"{k:16s} {mean[k]:10.3f}")

    header = 'name,split,clips,frames,' + ','.join(keys)
    new = not os.path.exists(a.out)
    if not new and open(a.out).readline().strip() != header:
        a.out = a.out.replace('.csv', '_v2.csv')   # old file has other columns
        new = not os.path.exists(a.out)
    with open(a.out, 'a') as f:
        if new:
            f.write(header + '\n')
        f.write(f"{a.name},{split_name},{len(rows)},{int(w.sum())}," +
                ','.join(f'{mean[k]:.4f}' for k in keys) + '\n')
    print('summary appended to', a.out)


if __name__ == '__main__':
    main()
