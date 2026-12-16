"""S2C / ground-truth .npz (right_pose, left_pose (T,48), right_trans, left_trans (T,3), fps)
-> .hmotion for the Unity HandMotionPlayer and the local viewer.

Same conventions as demo/piano-hands.html in the repo:
  * both hands use the RIGHT MANO model, pose_mean added (smplx flat_hand_mean=False)
  * left hand = right MANO mirrored in x (S2C convention)
  * coordinates are OpenCV camera space (x right, y down, z forward, top-down camera)
Output: Unity frame (x right, y up, z away from the player), centred on the clip, metres.

  python s2c_to_hmotion.py in.npz out.hmotion
  python s2c_to_hmotion.py <folder> <outfolder>     (converts every *.npz)
  --keep-depth   use the raw camera depth (trans z). By default depth is replaced by one shared value:
                 in these files z (~19) jitters 5-14 cm per frame even in ground truth, which makes the
                 hands bob up and down by ~0.5 m; x/y are stable to ~1 mm.
  --raw-orient   keep the hands' raw tilt. By default each hand is rotated about its wrist by its
                 clip-average finger pitch (fingers raised 10-35 deg in the data, right hand most;
                 the overhead camera cannot see this tilt well). Frame-to-frame motion is unchanged.
"""
import os, struct, sys, numpy as np
from lbs import Mano

HERE = os.path.dirname(os.path.abspath(__file__))
M = Mano('D:/PianoDemo/live/MANO_RIGHT.pkl')
MEAN = M.mean.reshape(15, 3)


def get(z, *names):
    for n in names:
        if n in z.files: return np.asarray(z[n], np.float64)
    return None


KEEP_DEPTH = '--keep-depth' in sys.argv
if KEEP_DEPTH: sys.argv.remove('--keep-depth')
LEVEL = '--raw-orient' not in sys.argv     # default: remove each hand's clip-average finger pitch
if not LEVEL: sys.argv.remove('--raw-orient')


def convert(src, dst):
    z = np.load(src, allow_pickle=False)
    fps = float(z['fps']) if 'fps' in z.files else 30.0
    H = {}
    for h in ('right', 'left'):
        p = get(z, f'{h}_pose', f'{h}_pose_pred', f'pose_{h}', f'{h}_poses')
        t = get(z, f'{h}_trans', f'{h}_trans_pred', f'trans_{h}')
        if p is None or t is None: raise SystemExit(f'{src}: missing {h}_pose / {h}_trans; arrays: {z.files}')
        H[h] = (p.reshape(len(p), 48), t.reshape(len(t), 3))
    T = min(len(H['right'][0]), len(H['left'][0]))
    if not KEEP_DEPTH:
        zc = np.median(np.concatenate([H['right'][1][:, 2], H['left'][1][:, 2]]))
        for h in H: H[h][1][:, 2] = zc
    V, pitch_info = {}, {}
    toU = lambda a: np.stack([a[..., 0], -a[..., 2], -a[..., 1]], -1)
    for h, (P, Tr) in H.items():
        out = np.zeros((T, 778, 3)); joints = np.zeros((T, 16, 3))
        for f in range(T):
            pose = P[f].reshape(16, 3).copy(); pose[1:] += MEAN
            v, J = M.forward(pose)
            v = v + Tr[f]; J = J + Tr[f]
            if h == 'left': v[:, 0] *= -1; J[:, 0] *= -1   # S2C: left = mirrored right MANO
            out[f] = v; joints[f] = J
        # OpenCV camera (x right, y down, z forward) -> Unity (x right, y up = -z_cv, z away = -y_cv)
        V[h], JU = toU(out), toU(joints)
        # Mean finger pitch over the clip (wrist -> middle MCP). A single overhead camera barely sees
        # this tilt; both GT and S2C have the fingers raised ~10-35 deg, mostly on the right hand.
        d = JU[:, 4] - JU[:, 0]; d /= np.linalg.norm(d, axis=1, keepdims=True)
        p = float(np.arcsin(np.clip(d[:, 1], -1, 1)).mean())
        pitch_info[h] = np.degrees(p)
        if LEVEL:   # rotate about the wrist (x axis) by the clip-average pitch; per-frame motion unchanged
            c, s = np.cos(p), np.sin(p)
            R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])   # y' = c*y - s*z lowers raised fingers
            w = JU[:, :1, :]
            V[h] = (V[h] - w) @ R.T + w
    allv = np.concatenate([V['right'].reshape(-1, 3), V['left'].reshape(-1, 3)])
    off = np.array([allv[:, 0].mean(), np.percentile(allv[:, 1], 1) + 0.06, allv[:, 2].mean()])
    for h in V: V[h] = (V[h] - off).astype('<f4')
    fR = M.f.astype('<i4'); fL = M.f[:, ::-1].astype('<i4')   # mirrored hand: reverse winding
    with open(dst, 'wb') as fo:
        fo.write(b'HMOT'); fo.write(struct.pack('<ifiiiii', 1, fps, T, 778, len(fR), 778, len(fL)))
        fo.write(fR.tobytes()); fo.write(fL.tobytes())
        for f in range(T): fo.write(V['right'][f].tobytes()); fo.write(V['left'][f].tobytes())
    cR, cL = V['right'].mean((0, 1)), V['left'].mean((0, 1))
    print(f'{os.path.basename(src)} -> {os.path.basename(dst)}: {T} frames @ {fps:g} fps, '
          f'pitch levelled R {pitch_info["right"]:.0f} L {pitch_info["left"]:.0f} deg' + (' (kept)' if not LEVEL else '') + f', span {np.round(np.ptp(allv, 0), 3)} m')


if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    if os.path.isdir(src):
        os.makedirs(dst, exist_ok=True)
        for n in sorted(os.listdir(src)):
            if n.endswith('.npz'): convert(os.path.join(src, n), os.path.join(dst, n[:-4] + '.hmotion'))
    else:
        convert(src, dst)
