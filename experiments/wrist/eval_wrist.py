"""Stage 1 (wrist) evaluation on the 197 test clips: every trained run, the earlier systems and
reference baselines, with the same clips and frames for all.

Metrics per hand (x = along the keyboard, y = the other image direction; valid frames only):
  xy_cm      mean wrist XY error (the number in the earlier tables)
  offset_cm  error of the clip-mean position          (where the hand is on average)
  motion_cm  error after removing both clip means      (how the hand moves)
  sd_ratio   within-clip SD of prediction / reference  (1 = as much movement as the video)
  corr       Pearson correlation of x(t) with the reference within the clip
  speed_ratio mean frame-to-frame speed / reference
Baselines:
  static (train mean)   one fixed position per hand, from the training labels
  static (oracle mean)  each clip's own reference mean, no movement: the best any still hand can do
  <system> flattened    a system's prediction replaced by its own clip mean: if this is as good as
                        the system, the system's movement adds nothing
  pitch centroid (MIDI) oracle clip mean + a linear map from the played pitch to x, fitted on train
Intervals: 95% paired bootstrap over clips (5000 draws) of the difference to the reference system;
spread over training seeds is reported as mean ± SD of the per-seed results.

python eval_wrist.py --wc $OUT/cache --cache_dir $S/cache_8020 --runs $OUT/runs \
   --system "S2C (pretrained)=$S/cache_8020" --system "Model 2 stage 1 (original)=$S/cache_m2_hcaa" \
   --ref "Model 2 stage 1 (original)" --out $OUT/report
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import WIN, test_items  # noqa: E402

HANDS = {"right": (0, slice(1, 4)), "left": (4, slice(5, 8))}
KEYS = ["xy_cm", "offset_cm", "motion_cm", "sd_x", "sd_y", "corr_x", "corr_y", "speed"]


def per_clip(pred, lab):
    """pred (240, 6) metres, lab (240, 8). -> {hand: dict or None}"""
    out = {}
    for h, (vc, sl) in HANDS.items():
        v = lab[:, vc] > 0.999
        if v.sum() < 30:
            out[h] = None
            continue
        p = pred[:, :3] if h == "right" else pred[:, 3:]
        p, g = p[v, :2].astype(np.float64), lab[v, sl][:, :2].astype(np.float64)
        pc, gc = p - p.mean(0), g - g.mean(0)
        sp, sg = p.std(0), g.std(0)
        both = v[1:] & v[:-1]
        P = pred[:, :2] if h == "right" else pred[:, 3:5]
        vp = np.linalg.norm(np.diff(P, axis=0)[both], axis=1).mean() if both.any() else np.nan
        vg = np.linalg.norm(np.diff(lab[:, sl][:, :2], axis=0)[both], axis=1).mean() if both.any() else np.nan
        cor = [np.corrcoef(p[:, k], g[:, k])[0, 1] if sp[k] > 1e-7 and sg[k] > 1e-7 else 0.0 for k in (0, 1)]
        out[h] = dict(n=int(v.sum()), xy_cm=np.linalg.norm(p - g, axis=1).mean() * 100,
                      offset_cm=np.linalg.norm(p.mean(0) - g.mean(0)) * 100,
                      motion_cm=np.linalg.norm(pc - gc, axis=1).mean() * 100,
                      sd_x=sp[0] * 1000, sd_y=sp[1] * 1000, ref_sd_x=sg[0] * 1000, ref_sd_y=sg[1] * 1000,
                      corr_x=cor[0], corr_y=cor[1], speed=vp * 1000, ref_speed=vg * 1000)
    return out


def aggregate(rows):
    """rows: list of per-clip dicts (same clips for all systems). Frame-weighted errors, ratio of
    mean SDs, mean correlations."""
    w = np.array([r["n"] for r in rows], float)
    f = lambda k: np.array([r[k] for r in rows], float)
    return dict(xy_cm=np.average(f("xy_cm"), weights=w), offset_cm=np.mean(f("offset_cm")),
                motion_cm=np.average(f("motion_cm"), weights=w),
                sd_x_ratio=f("sd_x").mean() / f("ref_sd_x").mean(), sd_y_ratio=f("sd_y").mean() / f("ref_sd_y").mean(),
                sd_x_mm=f("sd_x").mean(), sd_y_mm=f("sd_y").mean(),
                corr_x=np.nanmean(f("corr_x")), corr_y=np.nanmean(f("corr_y")),
                speed_ratio=np.nanmean(f("speed")) / np.nanmean(f("ref_speed")))


def key_coord(p):
    oct_, pc = np.divmod(np.asarray(p) - 60, 12)
    return oct_ * 7 + np.array([0, .5, 1, 1.5, 2, 3, 3.5, 4, 4.5, 5, 5.5, 6])[pc]


def pitch_track(roll, hand):
    """Per-frame key coordinate of the highest (right) / lowest (left) sounding note, held over
    silences; NaN before the first note."""
    act = roll > 0.5
    out = np.full(len(roll), np.nan)
    last = np.nan
    for t in range(len(roll)):
        k = np.flatnonzero(act[t])
        if len(k):
            last = key_coord((k.max() if hand == "right" else k.min()) + 21)
        out[t] = last
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wc", required=True, help="prep_wrist.py output (lab_*, midi_*, meta_*)")
    ap.add_argument("--test_wc", default=None, help="test cache (prep_wrist.py --phases test); default --wc")
    ap.add_argument("--pred_name", default="pred_test197.npz")
    ap.add_argument("--cache_dir", required=True, help="folder with splits.json of the 197 test clips")
    ap.add_argument("--runs", required=True, help="folder with one sub-folder per run (<config>_s<seed>)")
    ap.add_argument("--system", action="append", default=[], help="name=folder with <clip>_s2c.npz")
    ap.add_argument("--ref", default=None, help="system or config the intervals are relative to")
    ap.add_argument("--mode", default="deployed", choices=["deployed", "nomask", "alibi"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wc = Path(a.wc)
    twc = Path(a.test_wc or a.wc)

    meta = json.load(open(twc / "meta_test.json"))
    lab_all = np.load(twc / "lab_test.npy")
    clips = [c[2] for c in meta["clips"]]
    labs = {c: lab_all[meta["offsets"][i]:meta["offsets"][i] + WIN] for i, c in enumerate(clips)}
    order = [it["clip"] for it in test_items(a.cache_dir) if it["clip"] in labs]

    preds = defaultdict(dict)        # system name -> clip -> (240, 6)
    groups = defaultdict(list)       # config -> [run names]
    for s in a.system:
        name, d = s.split("=", 1)
        for c in order:
            f = Path(d) / f"{c}_s2c.npz"
            if f.exists():
                z = np.load(f)
                preds[name][c] = np.concatenate([z["right_trans"][:WIN], z["left_trans"][:WIN]], 1)
    for rd in sorted(Path(a.runs).glob(f"*/{a.pred_name}")):
        run = rd.parent.name
        z = np.load(rd)
        P = z[a.mode]
        for c, p in zip(z["clips"], P):
            preds[run][str(c)] = p
        groups[re.sub(r"_s\d+$", "", run)].append(run)

    # baselines
    lt = np.load(wc / "lab_train.npy", mmap_mode="r")
    mean_r = lt[lt[:, 0] > .999, 1:4].mean(0)
    mean_l = lt[lt[:, 4] > .999, 5:8].mean(0)
    const = np.concatenate([mean_r, mean_l])
    for c in order:
        L = labs[c]
        preds["static (train mean)"][c] = np.tile(const, (WIN, 1))
        o = np.zeros((WIN, 6))
        for h, (vc, sl) in HANDS.items():
            v = L[:, vc] > .999
            m = L[v, sl].mean(0) if v.any() else np.zeros(3)
            col = 0 if h == "right" else 3
            o[:, col:col + 3] = m
        preds["static (oracle mean)"][c] = o
    for name in [x.split("=")[0] for x in a.system]:
        preds[name + " flattened"] = {c: np.tile(p.mean(0), (WIN, 1)) for c, p in preds[name].items()}

    # pitch-centroid baseline from the MIDI roll (oracle offset), slope fitted on train
    if (wc / "midi_train.npy").exists() and (twc / "midi_test.npy").exists() and \
            any(json.load(open(wc / "meta_train.json")).get("has_midi", [])):
        mtr = np.load(wc / "midi_train.npy", mmap_mode="r")
        mte = np.load(twc / "midi_test.npy", mmap_mode="r")
        mt = json.load(open(wc / "meta_train.json"))
        slopes = {}
        for h, (vc, sl) in HANDS.items():
            X, Y = [], []
            rng = np.random.default_rng(0)
            idx = [i for i, ok in enumerate(mt.get("has_midi", [])) if ok]
            for i in rng.permutation(idx)[:1500]:
                a0, b0 = mt["offsets"][i], mt["offsets"][i + 1]
                for s0 in range(a0, b0 - WIN + 1, WIN):
                    L = lt[s0:s0 + WIN]
                    k = pitch_track(np.asarray(mtr[s0:s0 + WIN]), h)
                    v = (L[:, vc] > .999) & np.isfinite(k)
                    if v.sum() < 30:
                        continue
                    X.append(k[v] - k[v].mean()); Y.append(L[v, sl.start] - L[v, sl.start].mean())
            X, Y = np.concatenate(X), np.concatenate(Y)
            slopes[h] = float((X * Y).sum() / (X * X).sum())
            print(f"pitch slope {h}: {slopes[h] * 1000:.2f} mm per white key, r = {np.corrcoef(X, Y)[0, 1]:.3f}")
        has = meta.get("has_midi", [])
        for i, c in enumerate(clips):
            if c not in order or not (has and has[i]):
                continue
            o = preds["static (oracle mean)"][c].copy()
            roll = np.asarray(mte[meta["offsets"][i]:meta["offsets"][i] + WIN])
            for h, (vc, sl) in HANDS.items():
                k = pitch_track(roll, h)
                L = labs[c]
                v = (L[:, vc] > .999) & np.isfinite(k)
                if v.sum() < 2:
                    continue
                k = np.where(np.isfinite(k), k, k[v].mean())
                col = 0 if h == "right" else 3
                o[:, col] = o[:, col] + slopes[h] * (k - k[v].mean())
            preds["pitch centroid (MIDI, oracle mean)"][c] = o
        json.dump(slopes, open(out / "pitch_slopes.json", "w"))

    # per-clip metrics on the common clip set (per hand)
    names = list(preds)
    pc = {n: {c: per_clip(preds[n][c], labs[c]) for c in order if c in preds[n]} for n in names}
    common = {h: [c for c in order if all(c in pc[n] and pc[n][c][h] is not None for n in names
                                          if not n.startswith("pitch"))] for h in HANDS}
    print("common clips:", {h: len(v) for h, v in common.items()})
    json.dump({n: {c: v for c, v in d.items()} for n, d in pc.items()}, open(out / "per_clip.json", "w"),
              default=float)

    table = []
    for n in names:
        for h in HANDS:
            cs = [c for c in common[h] if c in pc[n] and pc[n][c][h] is not None]
            if not cs:
                continue
            r = aggregate([pc[n][c][h] for c in cs])
            table.append(dict(system=n, hand=h, clips=len(cs), **r))
    # seed groups: mean and SD across runs
    gtable = []
    for g, runs in groups.items():
        for h in HANDS:
            rs = [t for t in table if t["system"] in runs and t["hand"] == h]
            if not rs:
                continue
            row = dict(system=g, hand=h, seeds=len(rs), clips=rs[0]["clips"])
            for k in [k for k in rs[0] if k not in ("system", "hand", "clips")]:
                v = np.array([t[k] for t in rs])
                row[k] = float(v.mean()); row[k + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            gtable.append(row)

    # paired bootstrap vs ref (seed-averaged per-clip metrics for groups)
    def clip_vals(name, h, k):
        runs = groups.get(name, [name])
        return np.array([np.mean([pc[r][c][h][k] for r in runs]) for c in common[h]])

    boot = []
    if a.ref:
        rng = np.random.default_rng(42)
        for h in HANDS:
            z = rng.integers(len(common[h]), size=(5000, len(common[h])))
            for n in list(groups) + [x.split("=")[0] for x in a.system] + ["static (oracle mean)"]:
                if n == a.ref:
                    continue
                for k in ("xy_cm", "motion_cm", "sd_x", "corr_x"):
                    try:
                        d = clip_vals(n, h, k) - clip_vals(a.ref, h, k)
                    except KeyError:
                        continue
                    b = d[z].mean(1)
                    boot.append(dict(system=n, hand=h, metric=k, diff=float(d.mean()),
                                     lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5))))

    def write(rows, path):
        if not rows:
            return
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})

    write(table, out / "wrist_all_runs.csv")
    write(gtable, out / "wrist_by_config.csv")
    write(boot, out / "wrist_bootstrap.csv")

    with open(out / "wrist_results.md", "w") as f:
        f.write(f"Prediction mode: {a.mode}. Common clips: right {len(common['right'])}, left {len(common['left'])}.\n\n")
        for h in HANDS:
            f.write(f"## {h} hand\n\n| system | seeds | XY err cm | offset cm | motion err cm | SD x ratio | SD y ratio | corr x | speed ratio |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
            rows = [r for r in gtable if r["hand"] == h] + [r for r in table if r["hand"] == h and
                                                             re.sub(r"_s\d+$", "", r["system"]) not in groups]
            for r in rows:
                sd = lambda k: f" ± {r[k + '_sd']:.2f}" if r.get(k + "_sd") else ""
                f.write(f"| {r['system']} | {r.get('seeds', '')} | {r['xy_cm']:.2f}{sd('xy_cm')} | {r['offset_cm']:.2f} | "
                        f"{r['motion_cm']:.2f}{sd('motion_cm')} | {r['sd_x_ratio']:.2f}{sd('sd_x_ratio')} | "
                        f"{r['sd_y_ratio']:.2f} | {r['corr_x']:.2f}{sd('corr_x')} | {r['speed_ratio']:.2f} |\n")
            f.write("\n")
        if boot:
            f.write(f"## Differences to {a.ref} (95% paired bootstrap over clips)\n\n| system | hand | metric | diff | CI |\n|---|---|---|---:|---|\n")
            for b in boot:
                f.write(f"| {b['system']} | {b['hand']} | {b['metric']} | {b['diff']:+.3f} | [{b['lo']:+.3f}, {b['hi']:+.3f}] |\n")
    # small trajectory export for figures: the 6 test clips with the most right-hand movement
    mv = sorted(common["right"], key=lambda c: -pc[names[0]][c]["right"]["ref_sd_x"])[:6]
    keep = [n for n in names if not n.endswith("flattened")]
    np.savez_compressed(out / "traj_examples.npz", clips=np.array(mv), names=np.array(keep),
                        gt=np.stack([labs[c] for c in mv]),
                        pred=np.stack([np.stack([preds[n].get(c, np.full((WIN, 6), np.nan)) for c in mv]) for n in keep]))
    print(open(out / "wrist_results.md").read())


if __name__ == "__main__":
    main()
