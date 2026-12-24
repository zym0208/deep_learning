"""Unified evaluation: score every model of a registry on the same test clips.

    python evaluate.py --registry models_wice.json --kin /path/to/private/tips.npz --out results
    python evaluate.py ... --only "HCAA,Self"          # (re)score some models only
    python evaluate.py ... --baselines                  # also the reference baselines

Writes, per model, results/models/<slug>/{motion.csv, keys.csv, meta.json}. Everything after that
(tables, intervals, figures) is report.py, which needs neither MANO nor the predictions, so the
small CSVs can be copied off the cluster and the report rebuilt anywhere.

Protocol (fixed for every thread, see README.md):
  clips      the 197 test clips of splits.json (first 8 s, one clip per test video); motion
             metrics on clips with a valid right hand (196), frame-weighted
  key hits   clips whose GT keyboard fit has RMS < 1 white key (147), per-clip mean
  GT         one canonical GT folder for all models; a model's own _gt.npz is checked against it
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ueval.data import BASELINES, KEYS, clip_notes, load_items, load_npz, load_registry, time_averaged  # noqa: E402
from ueval.keys import clip_keys  # noqa: E402
from ueval.kinematics import Kinematics  # noqa: E402
from ueval.motion import hand_metrics, pooled_fgd  # noqa: E402

G = {}       # per-worker globals


def slug(name):
    return re.sub(r"[^A-Za-z0-9._+-]+", "_", name).strip("_")


def _init(kin_path, gt_dir, data_root, notes_dir, with_keys):
    G["kin"] = Kinematics.load(kin_path) if kin_path else None
    G.update(gt_dir=Path(gt_dir), data_root=data_root, notes_dir=notes_dir, with_keys=with_keys)


def _score_clip(job):
    item, systems = job          # systems: list of (name, dir|None (=baseline)|"timeavg:<name>", suffix)
    c = item["clip"]
    gt = load_npz(G["gt_dir"] / f"{c}_gt.npz")
    clips, checks, motion = {}, {}, []
    for name, d, suffix in systems:
        if d is None:
            clips[name] = BASELINES[name](gt)
            continue
        if d.startswith("timeavg:"):
            src = d[len("timeavg:"):]
            if src in clips:
                clips[name] = time_averaged(clips[src], gt)
            continue
        f = Path(d) / f"{c}{suffix}"
        if not f.exists():
            checks[name] = "missing"
            continue
        try:
            clips[name] = load_npz(f)
        except Exception:                # e.g. a file still being written: counted as missing, model dropped below
            checks[name] = "missing"
            continue
        own = Path(d) / f"{c}_gt.npz"
        if own.exists():
            o = load_npz(own)
            diff = max(float(np.nanmax(np.abs(np.asarray(o[k], float) - np.asarray(gt[k], float)))) for k in KEYS)
            checks[name] = diff
    frames = {}
    for name, p in clips.items():
        for hand in ("right", "left"):
            r = hand_metrics(p, gt, hand, G["kin"])
            if r is not None:
                motion.append({"system": name, "clip": c, "hand": hand, **r})
                v = np.asarray(gt[f"valid_{hand}"]).reshape(-1) > 0.5
                frames[(name, hand)] = np.asarray(p[f"{hand}_pose"], float)[: len(v)][v]
    gframes = {h: np.asarray(gt[f"{h}_pose"], float)[np.asarray(gt[f"valid_{h}"]).reshape(-1) > 0.5]
               for h in ("right", "left")}
    keys, info = [], None
    if G["with_keys"] and G["kin"] is not None and G["kin"].has_tips:
        try:
            notes = clip_notes(G["data_root"], item, cache_dir=G["notes_dir"])
            info, rows = clip_keys(gt, {"Video reference": gt, **clips}, notes, G["kin"])
            for r in rows:
                keys.append({"clip": c, **(info or {}), **r})
        except Exception as e:           # a broken MIDI must not kill the whole evaluation
            info = {"error": repr(e)[:200]}
    return c, motion, keys, info, checks, frames, gframes


def _ready(m, clip_ids, settle_s=180, recent_s=3600):
    """(number of prediction files present, problem or None). A complete folder still counts as not ready
    if a file changed in the last settle_s seconds, or a file written in the last recent_s seconds won't open."""
    d = Path(m["dir"])
    if not d.is_dir():
        return 0, None
    have = [f for f in (d / f"{c}{m['suffix']}" for c in clip_ids) if f.exists()]
    if len(have) < len(clip_ids):
        return len(have), None
    now = time.time()
    ages = [now - f.stat().st_mtime for f in have]
    if min(ages) < settle_s:
        return len(have), f"newest prediction only {min(ages):.0f} s old (still being written?)"
    for f, age in zip(have, ages):
        if age < recent_s:
            try:
                load_npz(f)
            except Exception as e:
                return len(have), f"unreadable {f.name}: {e!r}"[:200]
    return len(have), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", required=True)
    ap.add_argument("--kin", default=os.environ.get("UEVAL_KIN"),
                    help="private tips.npz (prepare_tips.py) or MANO_RIGHT.pkl (no key hits then)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--only", default=None, help="comma-separated model names")
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--no_keys", action="store_true")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--limit", type=int, default=None, help="first N clips (smoke test)")
    ap.add_argument("--time_averaged", default=None,
                    help="comma-separated model names: also score each one's own clip-mean (motionless) version")
    ap.add_argument("--allow_partial", action="store_true", help="also score models with missing clips")
    ap.add_argument("--settle_s", type=float, default=180,
                    help="a complete folder whose newest prediction is younger than this is not scored yet")
    a = ap.parse_args()

    reg = load_registry(a.registry)
    items = load_items(reg["splits"])[: a.limit]
    models = reg["models"]
    if a.only:
        want = [s.strip() for s in a.only.split(",")]
        unknown = set(want) - {m["name"] for m in models}
        assert not unknown, f"not in registry: {unknown}"
        models = [m for m in models if m["name"] in want]
    clip_ids = [it["clip"] for it in items]
    ready, skipped = [], []
    for m in models:          # models whose predictions are not (all) there yet are skipped, not half-scored
        n, problem = _ready(m, clip_ids, a.settle_s)
        (ready if (n == len(clip_ids) and not problem) or a.allow_partial else skipped).append(m) if n else skipped.append(m)
        if 0 < n < len(clip_ids):
            print(f"  {m['name']}: only {n}/{len(clip_ids)} predictions", flush=True)
        if problem:
            print(f"  {m['name']}: {problem}", flush=True)
    for m in skipped:
        print(f"SKIP (predictions not complete): {m['name']} {m['dir']}", flush=True)
    models = ready
    systems = [(m["name"], m["dir"], m["suffix"]) for m in models]
    if a.baselines:
        systems += [(b, None, None) for b in BASELINES]
    if a.time_averaged:
        want = [s.strip() for s in a.time_averaged.split(",")]
        systems += [(f"{n} | time-averaged", f"timeavg:{n}", None) for n in want if n in {m["name"] for m in models}]
    out = Path(a.out)
    notes_dir = out / "notes"
    print(f"{len(items)} clips, {len(systems)} systems, kin={a.kin}", flush=True)

    t0 = time.time()
    res = []
    with Pool(a.workers, _init, (a.kin, reg["gt_dir"], reg.get("data_root"), notes_dir, not a.no_keys)) as pool:
        for i, r in enumerate(pool.imap(_score_clip, [(it, systems) for it in items])):
            res.append(r)
            if i % 20 == 0:
                print(f"  {i + 1}/{len(items)} clips, {time.time() - t0:.0f} s", flush=True)

    if not a.allow_partial:      # a prediction that could not be read during scoring: drop the model, never half-score it
        bad = {n for r in res for n, v in r[4].items() if v == "missing"}
        for n in sorted(bad):
            print(f"SKIP (unreadable predictions during scoring): {n}", flush=True)
        systems = [s for s in systems if s[0] not in bad]
        models = [m for m in models if m["name"] not in bad]
    names = [s[0] for s in systems] + (["Video reference"] if not a.no_keys else [])
    for name in names:
        d = out / "models" / slug(name)
        d.mkdir(parents=True, exist_ok=True)
        motion = [m for _, ms, *_ in res for m in ms if m["system"] == name]
        keys = [k for _, _, ks, *_ in res for k in ks if k["system"] == name]
        for fname, rows in (("motion.csv", motion), ("keys.csv", keys)):
            if not rows:
                continue
            cols = list(dict.fromkeys(k for r in rows for k in r))
            with open(d / fname, "w", newline="") as f:
                w = csv.DictWriter(f, cols)
                w.writeheader()
                w.writerows(rows)
        m = next((m for m in models if m["name"] == name), {"name": name, "config": name})
        checks = [r[4].get(name) for r in res]
        meta = {**m, "n_clips": len(items),
                "missing": [r[0] for r in res if r[4].get(name) == "missing"],
                "max_gt_mismatch": max([c for c in checks if isinstance(c, float)], default=None),
                "pooled_fgd": {h: pooled_fgd([r[6][h] for r in res if (name, h) in r[5]],
                                             [r[5][(name, h)] for r in res if (name, h) in r[5]])
                               for h in ("right", "left")} if name != "Video reference" else None,
                "evaluated": time.strftime("%Y-%m-%d %H:%M"), "kin": os.path.basename(a.kin or "")}
        (d / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
        print(f"{name}: {len(motion)} hand-clips, {len(keys)} key rows, missing {len(meta['missing'])}, "
              f"GT mismatch {meta['max_gt_mismatch']}", flush=True)
    errs = {r[0]: r[3]["error"] for r in res if r[3] and "error" in r[3]}
    if errs:
        print("key-hit errors:", json.dumps(errs, indent=1))
    print(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
