# Code snapshot from wICE (2026-12-24)

Exact code that produced the December results, copied from yumin's wICE scratch. No MANO files,
checkpoints, dataset files or predictions are included.

- `PianoMotion10M_wice/`: PianoMotion10M (Apache-2.0) as patched by Parnia for frozen HuBERT-base
  features (`--feat_root`, `--freeze_audio`), the GRU/MLP decoders and the 8020 split. Source of
  the stage-1 wrist predictor (`m2f_posi.slurm`, `train.py`), the Model 2 baseline (`m2f_diff.slurm`,
  `train_diffusion.py`), the decoder table (`eval_posi.py`) and the Model 2 prediction caches
  (`cache_predictions_m2.py`). On wICE: `$VSC_SCRATCH/PianoMotion10M` (= `shared_yumin/PianoMotion10M`).
- `S2C_finetune_wice/`: S2C (MIT) as used for the fine-tuning run `ft_real` (`train_diffusion.py`
  with `--pretrained_dir`, `ft_real_piece.slurm`, `patch_resume.py`), prediction caching
  (`cache_predictions.py`) and the first evaluation (`eval_metrics.py`). `ft_real_args*.txt` are the
  arguments of that run. On wICE: `$VSC_SCRATCH/s2c_ft`.
