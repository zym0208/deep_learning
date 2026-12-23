"""Model registry, clip list, MIDI notes and reference baselines."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

KEYS = ("right_pose", "left_pose", "right_trans", "left_trans")


def load_registry(path):
    """JSON: {"gt_dir": ..., "splits": ..., "data_root": ..., "models": [ {name, dir, ...} ],
    "comparisons": [[a, b], ...]}. Model fields:
      name     unique row name, e.g. "HCAA (run 2)"
      config   what the run is an instance of (rows with the same config are pooled over runs);
               default = name
      dir      folder with <clip><suffix> predictions
      suffix   default "_s2c.npz"
      run      training run index (default 0); sample_seed: sampling seed index (default 0)
      steps / sampler / sec_per_clip: optional, for the sampling-speed study
    """
    reg = json.loads(Path(path).read_text())
    for m in reg["models"]:
        m.setdefault("config", m["name"])
        m.setdefault("suffix", "_s2c.npz")
        m.setdefault("run", 0)
        m.setdefault("sample_seed", 0)
    names = [m["name"] for m in reg["models"]]
    assert len(names) == len(set(names)), "model names must be unique"
    return reg


def load_items(splits_json):
    items = json.loads(Path(splits_json).read_text())["test"]
    clips = [i["clip"] for i in items]
    assert len(clips) == len(set(clips))
    return items


def load_npz(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def clip_notes(data_root, item, duration=8.0, cache_dir=None):
    """MIDI notes of the first `duration` s of a cached clip (one MIDI per video, cut at the clip's
    start_frame; see tools/keypress_eval.py). Cached as JSON so later runs need no MIDI/mido."""
    c = item["clip"]
    if cache_dir is not None:
        f = Path(cache_dir) / f"{c}_notes.json"
        if f.exists():
            return json.loads(f.read_text())["notes"]
    root = Path(data_root)
    per_clip = root / "midi" / item["up"] / item["video"] / f"{c}.mid"
    if per_clip.exists():
        midi, start = per_clip, 0.0
    else:
        ann = json.loads((root / "annotation" / item["up"] / item["video"] / f"{c}.json").read_text())
        midi, start = root / "midi" / item["up"] / f"{item['video']}.mid", float(ann["start_frame"]) / float(ann.get("fps", 30))
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from refiner.keypress import read_midi_notes
    notes = read_midi_notes(midi, start, duration)
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        (Path(cache_dir) / f"{c}_notes.json").write_text(json.dumps({"midi": midi.name, "start": start, "notes": notes}))
    return notes


# ---------------------------------------------------------------- reference baselines
def _filled(gt, hand):
    """GT arrays of one hand with invalid frames filled by linear interpolation (edges: nearest)."""
    valid = np.asarray(gt[f"valid_{hand}"]).reshape(-1) > 0.5
    out = {}
    for k in (f"{hand}_pose", f"{hand}_trans"):
        x = np.asarray(gt[k], float).copy()
        if valid.any() and not valid.all():
            t = np.arange(len(x))
            for j in range(x.shape[1]):
                x[:, j] = np.interp(t, t[valid], x[valid, j])
        out[k] = x
    return out, valid


def baseline_static(gt):
    """Oracle static hands: every frame = the clip's mean GT pose and wrist position (valid frames).
    Shows what the error metrics give a model that does not move at all but is perfectly placed."""
    out = {}
    for hand in ("right", "left"):
        arr, valid = _filled(gt, hand)
        for k, x in arr.items():
            m = x[valid].mean(0) if valid.any() else x.mean(0)
            out[k] = np.repeat(m[None], len(x), 0)
    return out


def baseline_shifted(gt, seconds=2.0, fps=30):
    """The clip's own GT motion played `seconds` late (circular). Same hands, same placement,
    realistic motion, wrong timing: separates 'right timing' from 'plausible hands near the keys'."""
    out = {}
    for hand in ("right", "left"):
        arr, _ = _filled(gt, hand)
        for k, x in arr.items():
            out[k] = np.roll(x, int(round(seconds * fps)), axis=0)
    return out


BASELINES = {"Static hands (oracle mean)": baseline_static,
             "Video shifted 2 s": baseline_shifted}


def time_averaged(pred, gt):
    """A model's own prediction with every frame replaced by its mean over the clip's GT-valid frames:
    same placement and average hand shape as the model, no motion. If this scores better than the
    model itself, the frame-wise error metric rewards predicting the mean rather than moving."""
    out = {}
    for hand in ("right", "left"):
        valid = np.asarray(gt[f"valid_{hand}"]).reshape(-1) > 0.5
        for k in (f"{hand}_pose", f"{hand}_trans"):
            x = np.asarray(pred[k], float)
            m = x[: len(valid)][valid].mean(0) if valid.any() else x.mean(0)
            out[k] = np.repeat(m[None], len(x), 0)
    return out
