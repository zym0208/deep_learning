"""Seen vs unseen uploaders: wrist XY error and key hit per group, from finished unified-evaluation results.

    python split_by_uploader.py --results results --splits splits.json [--ups 1467634,66685747] \
        [--models "S2C pretrained,Model 2"] [--out results/report/uploader_split.md]

S2C's released wrist (position) predictor was trained on two uploaders only. This tests whether its wrist
error is lower on the test videos of those uploaders than on the rest, with another model as a control
(difference in differences). Groups are resampled separately (stratified clip bootstrap, 10,000 resamples);
the same resampled clips are used for every model, so the between-model differences are paired.
Wrist XY: frame-weighted mean per hand, as in tables.md. Key hit: main setting, clips whose keyboard fit is
under one white key, per-clip mean (both hands' fingertips), as in tables.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from report import load  # noqa: E402
from ueval.keys import MAIN_TOL, MAIN_WINDOW  # noqa: E402
from ueval.stats import N_BOOT, SEED, wmean  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--splits", required=True, help="splits.json of the registry (test items carry 'up')")
    ap.add_argument("--ups", default="1467634,66685747")
    ap.add_argument("--models", default="S2C pretrained,Model 2")
    ap.add_argument("--fit_max", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--counts", default=None, help="CSV up,n_train_videos,n_valid_videos,n_test_videos (adds a table)")
    a = ap.parse_args()
    _, systems, configs, _ = load(a.results, None)
    items = json.loads(Path(a.splits).read_text())["test"]
    seen_ups = {u.strip() for u in a.ups.split(",")}
    up_of = {it["clip"]: str(it["up"]) for it in items}
    models = [m.strip() for m in a.models.split(",")]
    for m in models:
        assert m in configs, f"not in results: {m}"
    ref_keys = systems["Video reference"]["keys"] if "Video reference" in systems else []
    key_clips = sorted({r["clip"] for r in ref_keys if r["kb_rms_keys"] < a.fit_max})

    def motion(config, hand, metric):
        """clip -> (value, frames), averaged over the config's runs/seeds."""
        acc = {}
        for name in configs[config]:
            for r in systems[name]["motion"]:
                if r["hand"] == hand and np.isfinite(r.get(metric, np.nan)):
                    acc.setdefault(r["clip"], []).append((r[metric], r["frames"]))
        return {c: (np.mean([v for v, _ in vs]), vs[0][1]) for c, vs in acc.items()}

    def keyhit(config):
        acc = {}
        for name in configs.get(config, [config]):
            for r in systems[name]["keys"]:
                if r["variant"] == "main" and r["window"] == MAIN_WINDOW and abs(r["tol"] - MAIN_TOL) < 1e-9:
                    acc.setdefault(r["clip"], []).append(r["hit"] * 100)
        return {c: float(np.mean(v)) for c, v in acc.items()}

    rng = np.random.default_rng(SEED)
    rows, md = [], []
    md.append(f"# Seen vs unseen uploaders (seen = {', '.join(sorted(seen_ups))}: the uploaders S2C's released wrist "
              f"predictor was trained on)\n")
    md.append("Mean [95% stratified clip-bootstrap interval, {:,} resamples]. Δ = seen − unseen; "
              "DiD = (Δ of model) − (Δ of the control, the last model listed). Videos of both groups are unseen "
              "by every model (no test video is in any training list). Caveats: the seen group is only two uploaders, so "
              "training exposure is confounded with those two uploaders' recording set-ups (the control model and the "
              "video's own key hit, equal in both groups, speak against an easier group); clips of one uploader are "
              "correlated, so the clip bootstrap understates the uncertainty of the group contrast.\n".format(N_BOOT))
    measures = [("wrist_xy_cm", "right", "Wrist XY right (cm)"), ("wrist_xy_cm", "left", "Wrist XY left (cm)"),
                ("rot_all_deg", "right", "Rotation right (°)"), ("key", None, "Key hit (%)")]
    for metric, hand, label in measures:
        data = {}
        for m in models + (["Video reference"] if metric == "key" and "Video reference" in systems else []):
            if metric == "key":
                kh = keyhit(m)
                data[m] = {c: (kh[c], 1.0) for c in key_clips if c in kh}
            else:
                data[m] = motion(m, hand, metric)
        common = sorted(set.intersection(*[set(d) for d in data.values()]))
        groups = {g: [c for c in common if (up_of.get(c) in seen_ups) == (g == "seen")] for g in ("seen", "unseen")}
        idx = {g: rng.integers(0, len(cl), size=(N_BOOT, len(cl))) for g, cl in groups.items()}

        def dist(m, g):
            x = np.array([data[m][c][0] for c in groups[g]], float)
            w = np.array([data[m][c][1] for c in groups[g]], float)
            return wmean(x, w), (x * w)[idx[g]].sum(1) / w[idx[g]].sum(1)

        md.append(f"\n## {label} (clips: {len(groups['seen'])} seen, {len(groups['unseen'])} unseen)\n")
        md.append("| Model | Seen | Unseen | Δ seen − unseen | DiD vs " + models[-1] + " | − " + models[-1] +
                  ", seen (paired) | − " + models[-1] + ", unseen (paired) |\n|---|---|---|---|---|---|---|")
        ctrl = {g: dist(models[-1], g) for g in groups}
        cd = ctrl["seen"][1] - ctrl["unseen"][1]
        for m in data:
            s, u = dist(m, "seen"), dist(m, "unseen")
            d = s[1] - u[1]
            q = lambda b: (float(np.quantile(b, .025)), float(np.quantile(b, .975)))  # noqa: E731
            row = dict(measure=label, model=m, seen=s[0], seen_lo=q(s[1])[0], seen_hi=q(s[1])[1],
                       unseen=u[0], unseen_lo=q(u[1])[0], unseen_hi=q(u[1])[1], n_seen=len(groups["seen"]),
                       n_unseen=len(groups["unseen"]), delta=s[0] - u[0], delta_lo=q(d)[0], delta_hi=q(d)[1])
            did = ""
            if m != models[-1] and m != "Video reference":
                dd = d - cd
                e = (s[0] - u[0]) - (ctrl["seen"][0] - ctrl["unseen"][0])
                row.update(did=e, did_lo=q(dd)[0], did_hi=q(dd)[1])
                did = f"{e:+.2f} [{q(dd)[0]:+.2f}, {q(dd)[1]:+.2f}]"
                for g in groups:             # paired difference to the control within each group
                    gd = dist(m, g)[1] - ctrl[g][1]
                    e = dist(m, g)[0] - ctrl[g][0]
                    row.update({f"vs_ctrl_{g}": e, f"vs_ctrl_{g}_lo": q(gd)[0], f"vs_ctrl_{g}_hi": q(gd)[1]})
                    did += f" | {e:+.2f} [{q(gd)[0]:+.2f}, {q(gd)[1]:+.2f}]"
            else:
                did += " | | "
            rows.append(row)
            md.append(f"| {m} | {s[0]:.2f} [{row['seen_lo']:.2f}, {row['seen_hi']:.2f}] | "
                      f"{u[0]:.2f} [{row['unseen_lo']:.2f}, {row['unseen_hi']:.2f}] | "
                      f"{row['delta']:+.2f} [{row['delta_lo']:+.2f}, {row['delta_hi']:+.2f}] | {did} |")
    md.append("\n## Wrist XY right (cm) per uploader (frame-weighted; test videos per uploader in brackets)\n")
    md.append("| Uploader | Seen by S2C wrist | " + " | ".join(models) + " |\n|---|---|" + "---|" * len(models))
    wr = {m: motion(m, "right", "wrist_xy_cm") for m in models}
    ups = sorted({up_of[c] for c in up_of}, key=lambda u: -sum(up_of[c] == u for c in up_of))
    for u in ups:
        cl = [c for c in up_of if up_of[c] == u and all(c in wr[m] for m in models)]
        if cl:
            vals = [wmean([wr[m][c][0] for c in cl], [wr[m][c][1] for c in cl]) for m in models]
            md.append(f"| {u} ({len(cl)}) | {'yes' if u in seen_ups else 'no'} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    if a.counts and Path(a.counts).exists():
        with open(a.counts) as f:
            cnt = list(csv.DictReader(f))
        tot = {k: sum(int(r[k]) for r in cnt) for k in ("n_train_videos", "n_valid_videos", "n_test_videos")}
        md.append("\n## Videos per uploader in our split (pianomotion_8020 train / valid / test lists)\n")
        md.append(f"Totals {tot['n_train_videos']} / {tot['n_valid_videos']} / {tot['n_test_videos']} over {len(cnt)} uploaders. "
                  "The split is video-disjoint, not uploader-disjoint: every test uploader also has training videos, so "
                  "for our own models every test video is from an uploader seen in training.\n")
        md.append("| Uploader | Train | Valid | Test | Seen by S2C's released wrist predictor |\n|---|---|---|---|---|")
        for r in sorted(cnt, key=lambda r: -int(r["n_train_videos"])):
            md.append(f"| {r['up']} | {r['n_train_videos']} | {r['n_valid_videos']} | {r['n_test_videos']} | "
                      f"{'yes' if r['up'] in seen_ups else 'no'} |")
    out = Path(a.out or Path(a.results) / "report" / "uploader_split.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md) + "\n")
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(out.read_text())


if __name__ == "__main__":
    main()
