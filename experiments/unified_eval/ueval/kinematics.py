"""Rotations and MANO forward kinematics in plain numpy (no torch, no smplx).

The geodesic angle, the MANO loader and the joint forward kinematics follow Parnia's
parnia/eval_metrics.py; the fingertip skinning follows experiments/ablation/evaluate.py.
The left hand uses the dataset convention of PianoMotion10M (datasets/show.py): it is the
RIGHT MANO model driven by the left pose and translation, then mirrored by x -> -x.

Kinematic data come from either
  * tips.npz  (experiments/ablation/prepare_tips.py: J, pa, mean, v, w, D for the 5 tip vertices),
  * MANO_RIGHT.pkl (joints only; fingertips then need tips.npz).
Both are derived from the licensed MANO model: keep them private, never commit them.
"""
from __future__ import annotations

import pickle

import numpy as np

TIP_IDS = (744, 320, 443, 554, 671)       # thumb, index, middle, ring, pinky (smplx 'mano')


def rodrigues(aa):
    """axis-angle (..., 3) -> rotation matrices (..., 3, 3)."""
    aa = np.asarray(aa, dtype=np.float64)
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    k = aa / np.maximum(theta, 1e-12)
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    z = np.zeros_like(kx)
    K = np.stack([z, -kz, ky, kz, z, -kx, -ky, kx, z], -1).reshape(aa.shape[:-1] + (3, 3))
    th = theta[..., None]
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def geodesic_deg(Ra, Rb):
    """Angle in degrees between rotation matrices (..., 3, 3)."""
    R = np.swapaxes(Ra, -1, -2) @ Rb
    cos = (np.trace(R, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


class Kinematics:
    """MANO right-hand skeleton (+ optional fingertip skinning)."""

    def __init__(self, J, parents, hands_mean, tip_v=None, tip_w=None, tip_D=None):
        self.J = np.asarray(J, float)                     # (16, 3)
        self.parents = np.asarray(parents, int).copy()
        self.parents[0] = -1
        self.hands_mean = np.asarray(hands_mean, float).reshape(15, 3)
        self.tip_v, self.tip_w, self.tip_D = tip_v, tip_w, tip_D

    @property
    def has_tips(self):
        return self.tip_v is not None

    @classmethod
    def load(cls, path):
        if str(path).endswith(".npz"):
            m = np.load(path)
            if "v" in m.files:                            # tips.npz from prepare_tips.py
                return cls(m["J"], m["pa"], m["mean"], m["v"].astype(float), m["w"].astype(float),
                           m["D"].astype(float))
            return cls(m["J"], m["parents"], m["hands_mean"])
        J, parents, hm = _load_mano_pkl(path)
        return cls(J, parents, hm)

    def _global(self, pose48):
        """pose (T, 48) axis-angle relative to hands_mean -> (R_local (T,16,3,3), G (T,16,4,4))."""
        p = np.asarray(pose48, float).reshape(-1, 16, 3).copy()
        p[:, 1:] += self.hands_mean
        R = rodrigues(p)
        T = len(p)
        G = np.zeros((T, 16, 4, 4))
        for i in range(16):
            A = np.zeros((T, 4, 4))
            A[:, :3, :3] = R[:, i]
            A[:, 3, 3] = 1
            pi = self.parents[i]
            A[:, :3, 3] = self.J[i] - (self.J[pi] if pi >= 0 else 0)
            G[:, i] = A if pi < 0 else G[:, pi] @ A
        return R, G

    def joints(self, pose48, trans, left=False):
        """(T, 16, 3) joint positions in camera space (dataset convention for the left hand)."""
        _, G = self._global(pose48)
        j = G[:, :, :3, 3] + np.asarray(trans, float)[:, None, :]
        if left:
            j[..., 0] *= -1
        return j

    def tips(self, pose48, trans, left=False):
        """(T, 5, 3) fingertip vertices (linear blend skinning of 5 vertices)."""
        if not self.has_tips:
            raise RuntimeError("fingertips need tips.npz (experiments/ablation/prepare_tips.py)")
        R, G = self._global(pose48)
        G = G.copy()
        G[:, :, :3, 3] -= np.einsum("tijk,ik->tij", G[:, :, :3, :3], self.J)
        T = np.einsum("vi,tijk->tvjk", self.tip_w, G)
        V = self.tip_v + np.einsum("ijk,tk->tij", self.tip_D, (R[:, 1:] - np.eye(3)).reshape(len(R), -1))
        y = np.einsum("tvjk,tvk->tvj", T[:, :, :3, :3], V) + T[:, :, :3, 3] + np.asarray(trans, float)[:, None]
        if left:
            y[..., 0] *= -1
        return y


# ---------------------------------------------------------------- MANO pickle without chumpy
class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, s):
        if isinstance(s, tuple):
            s = next((x for x in s if isinstance(x, dict)), {})
        self.__dict__.update(s if isinstance(s, dict) else {})


def _dense(x):
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "toarray"):
        return x.toarray()
    d = getattr(x, "__dict__", {})
    if "indptr" in d:
        shape = d.get("_shape", d.get("shape"))
        out = np.zeros(shape)
        data, ind, ptr = d["data"], d["indices"], d["indptr"]
        csc = type(x).__name__.startswith("csc")
        for i in range(len(ptr) - 1):
            for j in range(ptr[i], ptr[i + 1]):
                if csc:
                    out[ind[j], i] = data[j]
                else:
                    out[i, ind[j]] = data[j]
        return out
    for key in ("x", "r", "a"):
        if key in d:
            return _dense(d[key])
    return np.asarray(x)


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):
            if module.startswith(("chumpy", "scipy")):
                return type(name, (_Stub,), {})
            raise


def _load_mano_pkl(path):
    with open(path, "rb") as f:
        m = _Unpickler(f, encoding="latin1").load()
    v = _dense(m["v_template"]).astype(float)
    J = _dense(m["J_regressor"]).astype(float) @ v
    parents = np.asarray(m["kintree_table"])[0].astype(int)
    hm = _dense(m["hands_mean"]).reshape(-1) if "hands_mean" in m else np.zeros(45)
    return J, parents, hm


def synthetic_kinematics(seed=0):
    """A fake MANO-like skeleton for tests (NOT MANO): 5 chains of 3 joints, tips beyond them."""
    rng = np.random.default_rng(seed)
    J = np.zeros((16, 3))
    parents = np.zeros(16, int)
    parents[0] = -1
    for f in range(5):
        base = np.array([0.02 * (f - 2), 0.08, 0.0])
        for k in range(3):
            i = 1 + 3 * f + k
            J[i] = base + np.array([0, 0.025 * k, 0])
            parents[i] = 0 if k == 0 else i - 1
    tip_v = J[[3, 6, 9, 12, 15]] + np.array([0, 0.02, 0])
    tip_w = np.zeros((5, 16))
    tip_w[np.arange(5), [3, 6, 9, 12, 15]] = 1
    tip_D = np.zeros((5, 3, 135))
    return Kinematics(J, parents, 0.05 * rng.standard_normal(45), tip_v, tip_w, tip_D)
