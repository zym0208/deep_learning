"""Tables for the report from results/models/*/{motion,keys}.csv (no MANO, no predictions needed).

    python report.py --results results --registry models_wice.json [--out results/report]

Writes tables.md (all tables, with the protocol), summary.csv (every config x hand x metric with
its 95% clip-bootstrap interval), paired.csv (registry comparisons), keys_curves.csv (tolerance /
window / calibration / fit-quality sensitivity) and runs.csv (between-training-run spread).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ueval.keys import MAIN_TOL, MAIN_WINDOW, PERTURB, TOLS, WINDOWS  # noqa: E402
from ueval.stats import boot_index, boot_stat, ci, paired, t_interval, wmean  # noqa: E402

REF = "Video reference"
ACC = [("rot_all_deg", "Rotation (°)"), ("rot_fingers_deg", "Finger rot. (°)"), ("rot_global_deg", "Global rot. (°)"),
       ("wrist_xy_cm", "Wrist XY (cm)"), ("mpjpe_rr_mm", "MPJPE-RR (mm)"),
       ("wrist_vel_err_cms", "Wrist vel. err (cm/s)"), ("fgd_paper", "FGD (paper)")]
AMP = [("wrist_sd_xy_mm_pred", "Wrist SD XY (mm)"), ("wrist_sd_xy_mm_ratio", "÷ video"),
       ("wrist_speed_cms_pred", "Wrist speed (cm/s)"), ("wrist_speed_cms_ratio", "÷ video"),
       ("finger_speed_degs_pred", "Finger speed (°/s)"), ("finger_speed_degs_ratio", "÷ video"),
       ("tip_speed_cms_pred", "Tip speed (cm/s)"), ("jerk_ratio", "Jerk ÷ video")]
UNWEIGHTED = {"fgd_paper", "fgd_valid", "smooth_paper"}      # the paper averages these per clip
LOWER_IS_BETTER = {k for k, _ in ACC} | {"fgd_valid", "smooth_paper"}


def read_csv(p):
    if not p.exists():
        return []
    with open(p) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def load(results, registry):
    reg = json.loads(Path(registry).read_text()) if registry else {"models": []}
    order = [m.get("config", m["name"]) for m in reg["models"]]
    systems = {}
    for d in sorted((Path(results) / "models").iterdir()):
        meta = json.loads((d / "meta.json").read_text())
        systems[meta["name"]] = dict(meta=meta, motion=read_csv(d / "motion.csv"), keys=read_csv(d / "keys.csv"))
    configs = defaultdict(list)
    for name, s in systems.items():
        configs[s["meta"].get("config", name)].append(name)
    names = list(dict.fromkeys([c for c in order if c in configs] + sorted(configs)))
    return reg, systems, configs, names


def fmt(v, lo=None, hi=None, d=2):
    if v is None or not np.isfinite(v):
        return "–"
    s = f"{v:.{d}f}"
    if lo is not None and np.isfinite(lo):
        s += f" [{lo:.{d}f}, {hi:.{d}f}]"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--registry", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fit_max", type=float, default=1.0, help="keyboard-fit RMS limit (white keys)")
    a = ap.parse_args()
    out = Path(a.out or Path(a.results) / "report")
    out.mkdir(parents=True, exist_ok=True)
    reg, systems, configs, cnames = load(a.results, a.registry)

    # ------------------------------------------------ common clip sets
    def clipset(name, hand):
        return {r["clip"] for r in systems[name]["motion"] if r["hand"] == hand}
    motion_names = [n for n in systems if systems[n]["motion"]]
    clips = {h: sorted(set.intersection(*[clipset(n, h) for n in motion_names])) for h in ("right", "left")}
    ref_keys = systems[REF]["keys"] if REF in systems else []
    kb_rms = {r["clip"]: r["kb_rms_keys"] for r in ref_keys}
    key_clips = sorted(c for c, v in kb_rms.items() if v < a.fit_max)
    notes = []
    for n in motion_names:
        miss = len(clipset(n, "right")) - len(clips["right"])
        if miss:
            notes.append(f"{n}: {miss} right-hand clips outside the common set")

    idx = {h: boot_index(len(clips[h])) for h in clips}
    kidx = boot_index(len(key_clips)) if key_clips else None

    def per_clip(config, hand, metric):
        """(values, weights) over the common clips, averaged over the config's runs/seeds."""
        vals, w = [], None
        for name in configs[config]:
            m = {r["clip"]: r for r in systems[name]["motion"] if r["hand"] == hand}
            vals.append([m[c].get(metric, np.nan) if c in m else np.nan for c in clips[hand]])
            w = [m[c]["frames"] if c in m else 0 for c in clips[hand]]
        v = np.nanmean(np.array(vals, float), 0) if vals else np.full(len(clips[hand]), np.nan)
        return v, (None if metric in UNWEIGHTED else np.array(w, float))

    def key_clip(config, variant="main", window=MAIN_WINDOW, tol=MAIN_TOL, field="hit", clipl=None):
        clipl = key_clips if clipl is None else clipl
        vals = []
        for name in configs[config] if config in configs else [config]:
            m = {r["clip"]: r[field] for r in systems[name]["keys"]
                 if r["variant"] == variant and r["window"] == window and abs(r["tol"] - tol) < 1e-9}
            vals.append([m.get(c, np.nan) for c in clipl])
        return np.nanmean(np.array(vals, float), 0)

    def has_keys(config):
        return any(systems[n]["keys"] for n in configs.get(config, [config]))

    mc0 = next(c for c in cnames if any(systems[n]["motion"] for n in configs[c]))
    summary, md = [], []
    md.append("# Unified evaluation\n")
    md.append(f"Motion: {len(clips['right'])} test clips with a valid right hand "
              f"({int(sum(per_clip(mc0, 'right', 'frames')[0]))} frames), {len(clips['left'])} with a valid left hand; "
              f"frame-weighted means (FGD and Smooth: per-clip means, as in the paper). "
              f"Key hits: {len(key_clips)} clips whose keyboard fit is under {a.fit_max:g} white key; per-clip mean. "
              f"Brackets: 95% interval from {idx['right'].shape[0]:,} clip-bootstrap resamples. "
              f"Configs with several training runs or sampling seeds: per-clip values averaged over runs first.\n")
    for n in notes:
        md.append(f"> {n}\n")

    # ------------------------------------------------ accuracy tables
    for hand in ("right", "left"):
        md.append(f"\n## Accuracy, {hand} hand\n")
        head = ["Model", "Runs"] + [t for _, t in ACC] + ["Pooled FGD"] + (["Key hit (%)"] if hand == "right" else [])
        md.append("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
        for cn in cnames:
            if not any(systems[n]["motion"] for n in configs[cn]):
                continue
            row = [cn, str(len(configs[cn]))]
            for k, _ in ACC:
                x, w = per_clip(cn, hand, k)
                m, lo, hi = ci(x, w, idx[hand])
                summary.append(dict(config=cn, hand=hand, metric=k, mean=m, lo=lo, hi=hi, n=len(clips[hand]), runs=len(configs[cn])))
                row.append(fmt(m, lo, hi, 1 if k in ("mpjpe_rr_mm", "wrist_vel_err_cms") else 2))
            pf = [systems[n]["meta"].get("pooled_fgd") or {} for n in configs[cn]]
            pfv = np.mean([p.get(hand, np.nan) for p in pf])
            summary.append(dict(config=cn, hand=hand, metric="pooled_fgd", mean=pfv, lo=np.nan, hi=np.nan, n=len(clips[hand]), runs=len(configs[cn])))
            row.append(fmt(pfv, d=3))
            if hand == "right":
                if has_keys(cn) and kidx is not None:
                    m, lo, hi = ci(key_clip(cn) * 100, None, kidx)
                    summary.append(dict(config=cn, hand="both", metric="key_hit_pct", mean=m, lo=lo, hi=hi, n=len(key_clips), runs=len(configs[cn])))
                    row.append(fmt(m, lo, hi, 1))
                else:
                    row.append("–")
            md.append("| " + " | ".join(row) + " |")
        if hand == "right" and REF in systems and kidx is not None:
            m, lo, hi = ci(key_clip(REF) * 100, None, kidx)
            summary.append(dict(config=REF, hand="both", metric="key_hit_pct", mean=m, lo=lo, hi=hi, n=len(key_clips), runs=1))
            md.append(f"| {REF} | – | " + " | ".join(["0"] * (len(ACC) + 1)) + f" | {fmt(m, lo, hi, 1)} |")

    # ------------------------------------------------ movement amplitude
    for hand in ("right", "left"):
        md.append(f"\n## Movement amplitude, {hand} hand (÷ video = model / video; 1 is right)\n")
        head = ["Model"] + [t for _, t in AMP]
        md.append("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
        ref_row = [REF]
        for k, _ in AMP:
            if k.endswith("_pred"):
                x, w = per_clip(mc0, hand, k.replace("_pred", "_gt"))
                ref_row.append(fmt(*ci(x, w, idx[hand]), d=1))
                summary.append(dict(config=REF, hand=hand, metric=k.replace("_pred", ""), mean=wmean(x, w), lo=np.nan, hi=np.nan, n=len(clips[hand]), runs=1))
            else:
                ref_row.append("1")
        md.append("| " + " | ".join(ref_row) + " |")
        for cn in cnames:
            if not any(systems[n]["motion"] for n in configs[cn]):
                continue
            if cn.endswith("time-averaged") or cn.startswith("Static"):
                md.append(f"| {cn} | " + " | ".join(["0 (motionless by construction)"] + ["–"] * (len(AMP) - 1)) + " |")
                continue
            row = [cn]
            for k, _ in AMP:
                if k.endswith("_ratio") and k != "jerk_ratio":
                    # ratio of means (robust to clips where the video barely moves)
                    base = k[:-6]
                    xp, w = per_clip(cn, hand, base + "_pred")
                    xg, _ = per_clip(cn, hand, base + "_gt")
                    b = boot_stat(xp, w, idx[hand]) / boot_stat(xg, w, idx[hand])
                    m = wmean(xp, w) / wmean(xg, w)
                    lo, hi = np.quantile(b, [0.025, 0.975])
                else:
                    x, w = per_clip(cn, hand, k)
                    if k == "jerk_ratio":
                        w = None
                        x = np.log(x)            # geometric mean of per-clip ratios
                        m, lo, hi = np.exp(ci(x, w, idx[hand]))
                    else:
                        m, lo, hi = ci(x, w, idx[hand])
                summary.append(dict(config=cn, hand=hand, metric=k, mean=m, lo=lo, hi=hi, n=len(clips[hand]), runs=len(configs[cn])))
                row.append(fmt(m, lo, hi, 2 if ("ratio" in k) else 1))
            md.append("| " + " | ".join(row) + " |")

    # ------------------------------------------------ key-hit sensitivity
    keyed = [c for c in cnames if has_keys(c) and c != REF] + ([REF] if REF in systems else [])
    curves = []
    if kidx is not None and keyed:
        md.append("\n## Key-hit sensitivity (% of onsets; same onsets for every system)\n")
        md.append("Tolerance in white-key widths at the onset frame:\n")
        md.append("| System | " + " | ".join(f"±{t:g} key" for t in TOLS) + " |\n|" + "---|" * (len(TOLS) + 1))
        for cn in keyed:
            vals = [key_clip(cn, tol=t).mean() * 100 for t in TOLS]
            curves += [dict(system=cn, kind="tol", x=t, hit=v) for t, v in zip(TOLS, vals)]
            md.append(f"| {cn} | " + " | ".join(f"{v:.1f}" for v in vals) + " |")
        md.append("\nTime window around the onset (±0.5 key):\n")
        md.append("| System | " + " | ".join(f"±{w} frames ({w / 30 * 1000:.0f} ms)" for w in WINDOWS) + " |\n|" + "---|" * (len(WINDOWS) + 1))
        for cn in keyed:
            vals = [key_clip(cn, window=w).mean() * 100 for w in WINDOWS]
            curves += [dict(system=cn, kind="window", x=w, hit=v) for w, v in zip(WINDOWS, vals)]
            md.append(f"| {cn} | " + " | ".join(f"{v:.1f}" for v in vals) + " |")
        md.append("\nKeyboard calibration perturbed, and cross-fitted keyboard (fit on one half of the clip, score the other):\n")
        vars_ = ["main"] + list(PERTURB) + ["crossfit"]
        md.append("| System | " + " | ".join(vars_) + " |\n|" + "---|" * (len(vars_) + 1))
        ranks = {}
        for cn in keyed:
            vals = [np.nanmean(key_clip(cn, variant=v)) * 100 for v in vars_]
            curves += [dict(system=cn, kind="calibration", x=v, hit=h) for v, h in zip(vars_, vals)]
            ranks[cn] = vals
            md.append(f"| {cn} | " + " | ".join(fmt(v, d=1) for v in vals) + " |")
        models_only = [c for c in ranks if c != REF and not c.startswith(("Static", "Video shifted"))]
        if len(models_only) > 1:
            order = [tuple(sorted(models_only, key=lambda c: -ranks[c][j])) for j in range(len(vars_))]
            md.append(f"\nModel ranking identical under all {len(vars_)} calibrations: **{len(set(order)) == 1}**.")
        md.append("\nTiming lift: hit rate at the onset minus the hit rate of the same notes 0.5 s / 1 s away "
                  "(mean of before and after; onsets with both frames inside the clip). Hands that are merely near the "
                  "played keys get no lift; 95% clip-bootstrap intervals.\n")
        offs = sorted({int(r["variant"][4:]) for n in systems for r in systems[n]["keys"] if str(r["variant"]).startswith("away")})
        md.append("| System | " + " | ".join(f"at onset / {o / 30:g} s away / lift" for o in offs) + " |\n|" + "---|" * (len(offs) + 1))
        for cn in keyed:
            cells = []
            for o in offs:
                at, aw = key_clip(cn, variant=f"at{o}") * 100, key_clip(cn, variant=f"away{o}") * 100
                e, lo, hi = ci(at - aw, None, kidx)
                summary.append(dict(config=cn, hand="both", metric=f"key_lift_{o}", mean=e, lo=lo, hi=hi, n=len(key_clips), runs=len(configs.get(cn, [cn]))))
                curves.append(dict(system=cn, kind="lift", x=o, hit=e))
                cells.append(f"{np.nanmean(at):.1f} / {np.nanmean(aw):.1f} / **{e:+.1f}** [{lo:+.1f}, {hi:+.1f}]")
            md.append(f"| {cn} | " + " | ".join(cells) + " |")
        md.append("\nBy keyboard-fit quality (RMS of the GT fit, white keys):\n")
        cuts = [0.5, 1.0, 1.5, np.inf]
        md.append("| System | " + " | ".join(f"< {c:g} ({sum(v < c for v in kb_rms.values())} clips)" for c in cuts) + " |\n|" + "---|" * (len(cuts) + 1))
        for cn in keyed:
            vals = []
            for cut in cuts:
                cl = sorted(c for c, v in kb_rms.items() if v < cut)
                vals.append(np.nanmean(key_clip(cn, clipl=cl)) * 100 if cl else np.nan)
            curves += [dict(system=cn, kind="fit", x=c, hit=v) for c, v in zip(cuts, vals)]
            md.append(f"| {cn} | " + " | ".join(fmt(v, d=1) for v in vals) + " |")

    # ------------------------------------------------ paired comparisons
    prs = []
    comps = reg.get("comparisons", [])
    for hand in ("right", "left"):
        if not comps:
            break
        md.append(f"\n## Paired comparisons (A − B, {hand} hand; 95% paired bootstrap interval, two-sided p)\n")
        if hand == "left":
            md.append("Key hit and timing lift are scored over both hands' onsets and appear in the right-hand table only.\n")
        mets = [k for k, _ in ACC] + ["wrist_sd_xy_mm_pred", "finger_speed_degs_pred"] + \
            (["key_hit_pct", "key_lift_30"] if hand == "right" else [])
        md.append("| A − B | " + " | ".join(mets) + " |\n|" + "---|" * (len(mets) + 1))
        for A, B in comps:
            if A not in configs or B not in configs:
                continue
            row = [f"{A} − {B}"]
            for k in mets:
                if k in ("key_hit_pct", "key_lift_30"):
                    if not (has_keys(A) and has_keys(B)) or kidx is None:
                        row.append("–"); continue
                    if k == "key_hit_pct":
                        xa, xb = key_clip(A) * 100, key_clip(B) * 100
                    else:
                        xa = (key_clip(A, variant="at30") - key_clip(A, variant="away30")) * 100
                        xb = (key_clip(B, variant="at30") - key_clip(B, variant="away30")) * 100
                    e, lo, hi, p = paired(xa, xb, None, kidx)
                else:
                    xa, w = per_clip(A, hand, k)
                    xb, _ = per_clip(B, hand, k)
                    e, lo, hi, p = paired(xa, xb, w, idx[hand])
                prs.append(dict(a=A, b=B, hand=hand if k not in ("key_hit_pct", "key_lift_30") else "both",
                                metric=k, diff=e, lo=lo, hi=hi, p=p))
                row.append(f"{e:+.2f} [{lo:+.2f}, {hi:+.2f}] p={p:.3f}")
            md.append("| " + " | ".join(row) + " |")

    # ------------------------------------------------ training runs / sampling seeds
    runs = []
    multi = [c for c in cnames if len(configs[c]) > 1]
    for hand in ("right", "left"):
        if not multi:
            break
        md.append(f"\n## Spread over training runs and sampling seeds ({hand} hand)\n")
        md.append("Each run scored on its own: mean ± SD over runs, then the individual runs in run order "
                  "(with 2-3 runs a t-interval is uninformative; it is in runs.csv). Key hit: both hands' onsets.\n")
        mets = ["rot_all_deg", "rot_global_deg", "mpjpe_rr_mm", "fgd_paper", "finger_speed_degs_pred"] + \
            (["key_hit_pct", "key_lift_30"] if hand == "right" else [])
        md.append("| Config | Runs | " + " | ".join(mets) + " |\n|" + "---|" * (len(mets) + 2))
        for cn in multi:
            row = [cn, str(len(configs[cn]))]
            names = sorted(configs[cn], key=lambda n: (systems[n]["meta"].get("run") or 0, systems[n]["meta"].get("sample_seed") or 0))
            for k in mets:
                vals = []
                for name in names:
                    if k in ("key_hit_pct", "key_lift_30"):
                        def km(variant):
                            m = {r["clip"]: r["hit"] for r in systems[name]["keys"] if r["variant"] == variant
                                 and r["window"] == MAIN_WINDOW and abs(r["tol"] - MAIN_TOL) < 1e-9}
                            return np.array([m.get(c, np.nan) for c in key_clips], float)
                        v = km("main") if k == "key_hit_pct" else km("at30") - km("away30")
                        vals.append(np.nanmean(v) * 100 if len(v) else np.nan)
                    else:
                        m = {r["clip"]: r for r in systems[name]["motion"] if r["hand"] == hand}
                        x = [m[c].get(k, np.nan) if c in m else np.nan for c in clips[hand]]
                        w = None if k in UNWEIGHTED else [m[c]["frames"] if c in m else 0 for c in clips[hand]]
                        vals.append(wmean(x, w))
                    runs.append(dict(config=cn, system=name, hand=hand if k not in ("key_hit_pct", "key_lift_30") else "both",
                                     metric=k, value=vals[-1], run=systems[name]["meta"].get("run"),
                                     sample_seed=systems[name]["meta"].get("sample_seed")))
                mu, lo, hi = t_interval(vals)
                runs.append(dict(config=cn, system="(t-interval)", hand=hand, metric=k, value=mu, lo=lo, hi=hi))
                row.append(f"{mu:.2f} ± {np.std(vals, ddof=1):.2f} (" + ", ".join(f"{v:.2f}" for v in vals) + ")")
            md.append("| " + " | ".join(row) + " |")

    # ------------------------------------------------ sampling speed
    sp = [n for n in systems if systems[n]["meta"].get("steps")]
    if sp:
        md.append("\n## Sampling steps: quality against time\n")
        md.append("Seconds per 8-s clip: median over clips of stage 1 + denoising at batch 1 (first clip = warm-up excluded), "
                  "synchronised; device named per row. Finger speed: ratio of means, model ÷ video; jerk: geometric mean of per-clip model ÷ video ratios, as in the amplitude table, with the paired factor to the reference (1 = as much as the video). Δ columns: paired difference to the same model's 1000-step official "
                  "sampler (95% clip-bootstrap interval). Configs with several sampling seeds are averaged per clip.\n")
        head = ["Model", "Sampler", "Spacing", "Steps", "s / clip", "Device", "Rotation (°)", "Δ rot.", "MPJPE-RR (mm)", "FGD (paper)",
                "Finger speed ÷ video", "Jerk ÷ video (× ref.)", "Key hit (%)", "Timing lift (pp)", "Δ lift"]
        md.append("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
        cfgs = {}
        for n in sp:
            me = systems[n]["meta"]
            cfgs.setdefault(me["config"], []).append(me)
        def lift(c):
            return (key_clip(c, variant="at30") - key_clip(c, variant="away30")) * 100
        order = sorted(cfgs, key=lambda c: (cfgs[c][0].get("model", ""), cfgs[c][0]["sampler"] != "official",
                                            cfgs[c][0]["sampler"], cfgs[c][0].get("spacing", ""), -cfgs[c][0]["steps"]))
        for cn in order:
            me = cfgs[cn][0]
            ref = next((c for c in cfgs if cfgs[c][0].get("model") == me.get("model") and cfgs[c][0]["sampler"] == "official"
                        and cfgs[c][0].get("amp", "none") == "none"), None)
            sec = np.nanmean([m.get("sec_per_clip") or np.nan for m in cfgs[cn]])
            x, w = per_clip(cn, "right", "rot_all_deg")
            vals = [fmt(*ci(x, w, idx["right"]), d=2)]
            if ref and ref != cn:
                xr, _ = per_clip(ref, "right", "rot_all_deg")
                e, lo, hi, p = paired(x, xr, w, idx["right"])
                vals.append(f"{e:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            else:
                vals.append("ref")
            for k in ("mpjpe_rr_mm", "fgd_paper"):
                x, w = per_clip(cn, "right", k)
                vals.append(fmt(*ci(x, w, idx["right"]), d=2))
            xp, w = per_clip(cn, "right", "finger_speed_degs_pred")
            xg, _ = per_clip(cn, "right", "finger_speed_degs_gt")
            vals.append(fmt(wmean(xp, w) / wmean(xg, w), d=2))
            jx, _ = per_clip(cn, "right", "jerk_ratio")
            jx = np.log(jx)                       # geometric mean of per-clip ratios, as in the amplitude table
            jm = float(np.exp(wmean(jx, None)))
            if ref and ref != cn:
                jr, _ = per_clip(ref, "right", "jerk_ratio")
                e, lo, hi, p = paired(jx, np.log(jr), None, idx["right"])
                vals.append(f"{jm:.2f} (×{np.exp(e):.2f} [{np.exp(lo):.2f}, {np.exp(hi):.2f}])")
            else:
                vals.append(f"{jm:.2f}")
            if has_keys(cn) and kidx is not None:
                vals.append(fmt(*ci(key_clip(cn) * 100, None, kidx), d=1))
                vals.append(fmt(*ci(lift(cn), None, kidx), d=1))
                if ref and ref != cn and has_keys(ref):
                    e, lo, hi, p = paired(lift(cn), lift(ref), None, kidx)
                    vals.append(f"{e:+.1f} [{lo:+.1f}, {hi:+.1f}]")
                else:
                    vals.append("ref" if ref == cn else "–")
            else:
                vals += ["–", "–", "–"]
            label = me["sampler"] + (f" ({me['amp']})" if me.get("amp", "none") != "none" else "")
            md.append(f"| {me.get('model', cn)} | {label} | {me.get('spacing', '')} | {me['steps']} | {fmt(sec, d=2)} | "
                      f"{me.get('gpu', '')} | " + " | ".join(vals) + " |")
            summary.append(dict(config=cn, hand="right", metric="sec_per_clip", mean=sec, lo=np.nan, hi=np.nan, n=len(clips["right"]), runs=len(cfgs[cn])))

    (out / "tables.md").write_text("\n".join(md) + "\n")
    for fname, rows in (("summary.csv", summary), ("paired.csv", prs), ("keys_curves.csv", curves), ("runs.csv", runs)):
        if rows:
            with open(out / fname, "w", newline="") as f:
                w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
                w.writeheader()
                w.writerows(rows)
    print((out / "tables.md").read_text())


if __name__ == "__main__":
    main()
