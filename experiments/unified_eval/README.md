# Unified evaluation (one protocol for every model)

Every model in the report is scored by this code, on the same clips, with the same ground truth,
the same keyboard fits and the same bootstrap resamples. Add your model to the registry, run
`eval.slurm`, and its rows appear in every table.

## Protocol

| | |
|---|---|
| Test clips | the 197 clips of `shared_yumin/cache_m2_hcaa/splits.json`: first 8 s (240 frames at 30 fps) of one clip per test video of `pianomotion_8020` |
| Ground truth | `shared_yumin/cache_8020/<clip>_gt.npz` for every model; a model's own `_gt.npz`, if present, is compared with it (`meta.json: max_gt_mismatch`) |
| Motion metrics | per hand, on frames where the video tracker found that hand; right hand: 196 clips, 45,549 frames (one clip has no right hand); frame-weighted means |
| Key hits | clips whose keyboard fit on the GT fingertips has RMS < 1 white key (147); per-clip hit rate, averaged over clips; all systems scored on the same onsets |
| Intervals | 95% percentile intervals from 10,000 clip-bootstrap resamples (seed 20261223), paired between models |
| Training runs / sampling seeds | registry entries with the same `config` are pooled: per-clip values averaged over runs for the main tables; a separate table gives mean ± SD and a t-interval over runs |

## Metrics

Accuracy: rotation error over 16 joints and over the 15 finger joints (geodesic, degrees), wrist
x-y error (cm, the paper's PD), root-relative MPJPE (mm, MANO skeleton), wrist velocity error
(cm/s), FGD as computed by PianoMotion10M (per clip over the 48-d pose frames, all frames, mean
over clips) and a pooled FGD over all valid test frames.

Movement amplitude, because a near-static wrist scores almost as well as a moving one on the
accuracy metrics: wrist SD in x-y, wrist speed, finger angular speed, fingertip speed relative
to the wrist, jerk; each also as model ÷ video (1 = as much motion as the video).

Key hits (fingertip proximity, not verified contact): hit = a fingertip within 0.5 white key of
the played key along the fitted keyboard at the MIDI onset frame. Sensitivity: tolerance 0.25 to
1.5 keys; time window ±0, ±2, ±4 frames; keyboard shifted by ±0.25/±0.5 key or scaled ±5%;
cross-fitted keyboard (fit on one half of the clip, score the other); clips grouped by fit RMS.

Reference baselines computed from the GT itself: **Static hands (oracle mean)** (the clip's mean
GT pose and wrist, never moving) and **Video shifted 2 s** (the clip's own GT, two seconds late).
A useful metric must rank a real model above these. With `--time_averaged` each listed model is
also scored as its own motionless version (every frame = its clip mean): if that scores better,
the frame-wise metric rewards predicting the mean rather than moving.

Timing lift (key hits): hit rate at the onset minus the hit rate of the same notes 0.5 s / 1 s
away. Hands that are only near the played keys get no lift; the plain hit rate cannot tell them
apart from hands that arrive on time.

Definitions are in the module docstrings: `ueval/motion.py`, `ueval/keys.py`, `ueval/stats.py`.

## Add a model

1. Write predictions in the cache format of `cache_predictions_m2.py`: `<clip>_s2c.npz` with
   `right_pose`, `left_pose` (240, 48) axis-angle in radians (fingers relative to MANO
   `hands_mean`, as PianoMotion10M stores them), `right_trans`, `left_trans` (240, 3) in metres,
   for all 197 clips of the splits file (same clip names).
2. Append to `models_wice.json` (or your own copy):
   `{"name": "HCAA seed 2", "config": "Model 2 + HCAA", "dir": "/path/to/cache", "run": 2}`.
   Same `config` = another training run of the same model. Optional: `sample_seed`, and for the
   sampling study `steps`, `sampler`, `sec_per_clip`, `model`.
3. `ONLY="HCAA seed 2" sbatch eval.slurm` (or `sbatch eval.slurm` for everything), then read
   `$VSC_SCRATCH/ueval/results/report/tables.md`. Comparisons for the paired table go in
   `"comparisons"`.

## Files

- `evaluate.py` scores clips (needs the private `tips.npz` from `../ablation/prepare_tips.py`; MANO-derived, never share it) and writes `results/models/<name>/{motion.csv, keys.csv, meta.json}`.
- `report.py` builds `tables.md`, `summary.csv`, `paired.csv`, `keys_curves.csv`, `runs.csv` from those CSVs alone (runs anywhere, no MANO).
- `figures.py` draws amplitude bars, per-clip wrist scatter, key-hit tolerance curves and the sampling-speed panels from the same CSVs.
- `merge_registry.py` merges the base registry with fragments in `$VSC_SCRATCH/ueval/registry.d/*.json` (and with `FINAL=1` the sampling runs), so a queued job scores models added after it was submitted.
- `check_reproduction.py` compares with the December numbers (motion metrics must match).
- `eval.slurm` runs all three on a wICE CPU node and packs the MANO-free results into a `.tgz`.
- Tests: `pytest tests/test_unified_eval.py` (synthetic data, no MANO).
