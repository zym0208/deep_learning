# Can fine-tuning make S2C better than the released model?

December result (`experiments/eval_results/Matched_results.csv`, 196 test clips): the fine-tuned
S2C ("ft_real", step 1,000) was worse than the released model (rotation 11.82 vs 11.03 deg,
MPJPE 22.29 vs 21.28 mm, key hits 52.5 vs 54.0 %); the wrist error was identical (4.30 cm)
because the wrist predictor was frozen. This folder tests why, and what helps.

## Hypotheses and the experiment for each

| # | Question | Experiment | Evidence it produces |
|---|---|---|---|
| H1 | Is the December gap real or sampling noise? (each test number was one random draw) | A: released and ft_real, 3 sampling seeds, same per-clip noise for both models | seed SD vs. model gap; paired bootstrap CI |
| H2 | Was the checkpoint choice noise? (4 batches of 2 random windows, random noise, never step 0) | C1: December recipe with full deterministic validation every 250 steps, plus the December validation repeated twice | disagreement of the two December validations at the same weights vs. the 0.0430/0.0444 gap; curve vs. step 0 |
| H3 | Did the recipe over-fit? (2 x 384M parameters, ~700 videos, batch 2 at twice the pretraining LR) | C2 batch 16, pretraining LR 5e-6, warm-up+cosine, EMA; C3 + L2-SP pull to released weights; C4 only the 75M-parameter audio-condition encoder; C5 clean (eval-mode) conditions | validation curves from step 0; best run tested once on test |
| H4 | Train/test mismatch at inference: upstream applies a causal ALiBi mask in its condition transformers only when batch size = 1, but trained with batch 8/16 (no mask) | A: released model with mask on (upstream) vs off, also mask off only in the wrist predictor | paired test differences |
| H5 | The released wrist predictor was trained on 2 uploaders only (args up_list); can it learn from our 707 training videos? | B: fine-tune Piano2Posi (HuBERT frozen, so pose U-Nets see the same audio features) | wrist XY error, validation curve and test |
| H6 | Did S2C already see our data? | audit: overlap of pianomotion_8020 with the official split, by video and uploader | counts |

Model selection always uses the 79 validation videos (one clip each, first 8 s, same protocol as test).
The 197 test clips are only predicted for the released model, the December model and the run chosen
on validation.

## Files

| File | Purpose |
|---|---|
| `s2c_common.py` | load released S2C, clip selection identical to `s2c_tools/cache_predictions.py`, mask control, batched sampler with per-clip seeds, metrics |
| `predict.py` | batched test/valid predictions, several seeds, cache format of `cache_predictions.py` (works with every evaluator, incl. `experiments/unified_eval`) |
| `finetune.py` | U-Net fine-tuning with step-0 and full validation, EMA, L2-SP, scopes, resume |
| `finetune_posi.py` | wrist-predictor fine-tuning with deterministic validation |
| `compare.py` | per-seed means, seed SD, paired bootstrap vs. a reference |
| `select_best.py` | validation-only selection and run summary |
| `audit_split.py` | split overlap with the official PianoMotion10M lists |
| `jobs/submit.sh`, `jobs/job.slurm` | wICE submission (`bash jobs/submit.sh audit A B C`, later `TEST`) |

Checks done locally on CPU with a tiny random S2C (same code paths): batched inference with mask on
reproduces upstream batch-1 inference to 1e-5; a clip's prediction does not depend on batch
composition; resume after a time limit continues the same run.
