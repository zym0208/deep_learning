"""End-to-end check of experiments/unified_eval on a synthetic test set (no MANO, no data).

The synthetic GT plays notes with its own fingertips on a known keyboard, so the GT must hit
~100 % of onsets, a noisy copy fewer, the static and time-shifted baselines fewer still, and
motion metrics must be 0 for a perfect copy.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
UE = ROOT / "experiments" / "unified_eval"
sys.path.insert(0, str(UE))
sys.path.insert(0, str(ROOT))

from ueval.kinematics import Kinematics, synthetic_kinematics  # noqa: E402
from ueval.motion import fid_frames, hand_metrics  # noqa: E402
from ueval.stats import boot_index, ci, paired  # noqa: E402

T = 240


def _gt_clip(rng):
    clip = {}
    for i, hand in enumerate(("right", "left")):
        t = np.arange(T) / 30
        x0 = 0.12 if hand == "right" else 0.10
        trans = np.stack([x0 + 0.04 * np.sin(2 * np.pi * 0.3 * t + rng.uniform(0, 6)),
                          0.01 * np.sin(2 * np.pi * 0.7 * t), np.full(T, 1.0)], 1)
        pose = 0.15 * np.sin(2 * np.pi * rng.uniform(0.2, 1.5, 48) * t[:, None] + rng.uniform(0, 6, 48))
        clip[f"{hand}_pose"], clip[f"{hand}_trans"] = pose.astype(np.float32), trans.astype(np.float32)
        v = np.ones(T, np.float32)
        if hand == "left":
            v[100:130] = 0
        clip[f"valid_{hand}"] = v
    clip["fps"] = 30
    return clip


def _notes_from(clip, kin, rng, step=0.0235):
    """Notes whose keys sit under a GT fingertip on the keyboard line o=(0,0), v=(23.5 mm, 0) at z = 1 m."""
    from refiner.keypress import image_plane
    tips = np.concatenate([kin.tips(clip["right_pose"], clip["right_trans"]),
                           kin.tips(clip["left_pose"], clip["left_trans"], left=True)], 1)
    tips2d = image_plane(tips)
    white = {0: 0, 1: 2, 2: 4, 3: 5, 4: 7, 5: 9, 6: 11}
    notes = []
    for f in range(5, T - 5, 7):
        h = rng.integers(0, 2)
        if h == 1 and clip["valid_left"][f] < 0.5:
            h = 0
        tip = tips2d[f, 5 * h + rng.integers(0, 5)]
        u = int(np.round(tip[0] / step))
        octave, w = divmod(u, 7)
        notes.append({"pitch": 60 + 12 * octave + white[w], "on": f / 30, "off": f / 30 + 0.2, "velocity": 64})
    return notes


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    d = tmp_path_factory.mktemp("ue")
    rng = np.random.default_rng(0)
    kin = synthetic_kinematics()
    np.savez(d / "tips.npz", J=kin.J, pa=kin.parents, mean=kin.hands_mean.reshape(-1),
             v=kin.tip_v, w=kin.tip_w, D=kin.tip_D)
    gt_dir, perfect, noisy, still = d / "gt", d / "perfect", d / "noisy", d / "still"
    half, broken = d / "half", d / "broken"
    for p in (gt_dir, perfect, noisy, still, half, broken):
        p.mkdir()
    items = []
    notes_dir = d / "out" / "notes"
    notes_dir.mkdir(parents=True)
    for i in range(12):
        c = f"BVtest{i:02d}_seq_0000"
        g = _gt_clip(rng)
        np.savez(gt_dir / f"{c}_gt.npz", **g)
        pred = {k: g[k] for k in ("right_pose", "left_pose", "right_trans", "left_trans")}
        np.savez(perfect / f"{c}_s2c.npz", **pred, fps=30)
        nz = {k: v + rng.normal(0, 0.05 if "pose" in k else 0.004, v.shape) for k, v in pred.items()}
        np.savez(noisy / f"{c}_s2c.npz", **nz, fps=30)
        st = {k: np.repeat(v.mean(0, keepdims=True), T, 0) for k, v in pred.items()}
        np.savez(still / f"{c}_s2c.npz", **st, fps=30)
        if i < 6:
            np.savez(half / f"{c}_s2c.npz", **nz, fps=30)      # a run still writing its predictions
        np.savez(broken / f"{c}_s2c.npz", **nz, fps=30)
        if i == 11:                                           # last file cut off mid-write
            f = broken / f"{c}_s2c.npz"
            f.write_bytes(f.read_bytes()[:100])
        np.savez(noisy / f"{c}_gt.npz", **g)                 # matching own GT
        (notes_dir / f"{c}_notes.json").write_text(json.dumps({"notes": _notes_from(g, kin, rng)}))
        items.append({"clip": c, "up": "u", "video": f"BVtest{i:02d}"})
    (d / "splits.json").write_text(json.dumps({"test": items}))
    reg = {"gt_dir": str(gt_dir), "splits": str(d / "splits.json"), "data_root": str(d),
           "models": [{"name": "Perfect", "dir": str(perfect)},
                      {"name": "Noisy", "dir": str(noisy)},
                      {"name": "Still", "dir": str(still)},
                      {"name": "Half", "dir": str(half)},
                      {"name": "Broken", "dir": str(broken)},
                      {"name": "Noisy run 2", "config": "Noisy", "dir": str(noisy), "run": 1},
                      {"name": "M ref s0", "config": "M @ official-official-1000", "dir": str(perfect), "steps": 1000,
                       "sampler": "official", "spacing": "official", "model": "M", "sec_per_clip": 10.0, "gpu": "fake"},
                      {"name": "M fast s0", "config": "M @ dpmpp2m-logsnr-15", "dir": str(noisy), "steps": 15,
                       "sampler": "dpmpp2m", "spacing": "logsnr", "model": "M", "sec_per_clip": 0.2, "gpu": "fake"}],
           "comparisons": [["Noisy", "Still"]]}
    (d / "reg.json").write_text(json.dumps(reg))
    subprocess.run([sys.executable, str(UE / "evaluate.py"), "--registry", str(d / "reg.json"), "--kin",
                    str(d / "tips.npz"), "--out", str(d / "out"), "--baselines", "--workers", "2",
                    "--time_averaged", "Noisy", "--settle_s", "0"], check=True)
    subprocess.run([sys.executable, str(UE / "report.py"), "--results", str(d / "out"), "--registry",
                    str(d / "reg.json")], check=True)
    return d


def test_incomplete_or_unreadable_folders_are_skipped(synthetic):
    done = {p.name for p in (synthetic / "out" / "models").iterdir()}
    assert "Noisy" in done and "Half" not in done and "Broken" not in done
    sys.path.insert(0, str(UE))
    import evaluate
    clips = [f"BVtest{i:02d}_seq_0000" for i in range(12)]
    m = {"dir": str(synthetic / "noisy"), "suffix": "_s2c.npz"}
    assert evaluate._ready(m, clips, settle_s=0) == (12, None)
    assert "still being written" in evaluate._ready(m, clips, settle_s=1e9)[1]
    assert evaluate._ready({**m, "dir": str(synthetic / "half")}, clips, settle_s=0) == (6, None)
    assert "unreadable" in evaluate._ready({**m, "dir": str(synthetic / "broken")}, clips, settle_s=0)[1]


def _summary(d):
    with open(d / "out" / "report" / "summary.csv") as f:
        return {(r["config"], r["hand"], r["metric"]): float(r["mean"]) for r in csv.DictReader(f)}


def test_perfect_copy_scores_zero(synthetic):
    s = _summary(synthetic)
    for k in ("rot_all_deg", "wrist_xy_cm", "mpjpe_rr_mm", "wrist_vel_err_cms"):
        assert abs(s[("Perfect", "right", k)]) < 1e-3, k
    assert abs(s[("Perfect", "right", "wrist_sd_xy_mm_ratio")] - 1) < 1e-6


def test_amplitude_exposes_static_model(synthetic):
    s = _summary(synthetic)
    assert s[("Still", "right", "wrist_sd_xy_mm_ratio")] < 1e-3
    assert s[("Still", "right", "finger_speed_degs_ratio")] < 1e-3
    md = (synthetic / "out" / "report" / "tables.md").read_text()
    assert "| Static hands (oracle mean) | 0 (motionless by construction) |" in md


def test_key_hits_order(synthetic):
    s = _summary(synthetic)
    ref = s[("Video reference", "both", "key_hit_pct")]
    assert ref > 90
    assert abs(s[("Perfect", "both", "key_hit_pct")] - ref) < 1e-6
    assert s[("Noisy", "both", "key_hit_pct")] < ref
    assert s[("Video shifted 2 s", "both", "key_hit_pct")] < ref


def test_runs_table_and_paired(synthetic):
    md = (synthetic / "out" / "report" / "tables.md").read_text()
    assert "Spread over training runs" in md and "Noisy − Still" in md
    meta = json.loads((synthetic / "out" / "models" / "Noisy" / "meta.json").read_text())
    assert meta["max_gt_mismatch"] == 0 and meta["missing"] == []


def test_fid_identity_and_stats():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(240, 6))
    assert abs(fid_frames(x, x)) < 1e-6
    assert fid_frames(x, x + 1) == pytest.approx(6.0, rel=1e-6)
    idx = boot_index(50, 2000, seed=0)
    a = rng.normal(size=50)
    m, lo, hi = ci(a, None, idx)
    assert lo < m < hi
    e, lo, hi, p = paired(a + 1, a, None, idx)
    assert e == pytest.approx(1) and lo == pytest.approx(1) and p == 0
    w = rng.uniform(1, 5, 50)
    m, lo, hi = ci(a, w, idx)
    assert m == pytest.approx(np.average(a, weights=w)) and lo < m < hi and hi - lo > 0.2


def test_left_hand_mirror_matches_dataset_convention():
    kin = synthetic_kinematics()
    pose = np.zeros((2, 48))
    trans = np.array([[0.1, 0.0, 1.0]] * 2)
    r, l = kin.joints(pose, trans), kin.joints(pose, trans, left=True)
    assert np.allclose(r[..., 0], -l[..., 0]) and np.allclose(r[..., 1:], l[..., 1:])


def test_hand_metrics_skips_invalid_hand():
    g = _gt_clip(np.random.default_rng(3))
    g["valid_right"] = np.zeros(T)
    assert hand_metrics(g, g, "right") is None


def test_timing_lift_and_time_averaged(synthetic):
    s = _summary(synthetic)
    assert abs(s[("Static hands (oracle mean)", "both", "key_lift_30")]) < 1e-9     # no motion, no lift
    assert s[("Video reference", "both", "key_lift_30")] > 10
    ta = "Noisy | time-averaged"
    assert abs(s[(ta, "right", "wrist_xy_cm")] - s[("Still", "right", "wrist_xy_cm")]) < 0.1


def test_sampling_table(synthetic):
    md = (synthetic / "out" / "report" / "tables.md").read_text()
    sec = md.split("## Sampling steps")[1]
    rows = [l for l in sec.splitlines() if l.startswith("| M |")]
    assert len(rows) == 2 and "| ref |" in rows[0] and "0.20" in rows[1]
