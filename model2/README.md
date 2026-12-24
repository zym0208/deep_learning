# Model 2 decoder variants

Model 2 = PianoMotion10M (arXiv 2406.09326), trained from scratch on our 80/20 split.
Stage 1 (piano2posi: HuBERT + wrist-position head) is trained once by Parnia (`m2s_posi`).
Stage 2 (the diffusion U-Net that makes the hand poses) is where we compare decoders; stage 1
is frozen there, so every variant gets exactly the same audio features and wrist guide.

Note on "frozen HuBERT": in the official `train.py` (stage 1) only HuBERT's CNN feature
extractor is frozen, its transformer layers are trained with the position head. In stage 2
all of stage 1, HuBERT included, is frozen. The report should say it this way.

| variant | what changes | files |
|---|---|---|
| baseline | nothing (Parnia's `m2s_diff`) | `parnia/m2s_diff.slurm` |
| **hcaa** (variant 2) | each hand is its own stream through a shared U-Net, plus a right/left embedding; at the bottleneck each hand attends to the other (S2C's cross-attention, arXiv 2504.09885) | `hcaa_unet.py` |

`hcaa` has 307 M parameters vs 274 M for the baseline (the extra is the 2048-d cross-attention);
one training step costs about twice as much, since the U-Net runs once per hand.

## Run on wICE

`run_variant.py` swaps the U-Net class and then runs the unchanged PianoMotion10M script, so
training, `eval.py` and Parnia's `cache_predictions_m2.py` all work as they are.

Stage 1 is Parnia's `m2f_posi_tf4` (frozen HuBERT, cached features in `pm_feats_hubert_base`);
the command is the same as her `m2f_diff` baseline (`m2f_all.slurm`, gpu_h100), only the U-Net differs.
```bash
sbatch model2/m2_hcaa_train.slurm      # 20k iterations; resubmit if it hits the time limit (it resumes)
sbatch model2/m2_hcaa_cache.slurm      # test-set npz for eval_job.slurm / keypress_eval.py
```
Baseline for comparison: best val loss 0.0531 at iteration 19999.

## Test on CPU

```bash
PM10M_ROOT=/path/to/PianoMotion10M pytest tests/test_model2_hcaa.py
```
Checks: same input/output shape as the baseline, the right hand's output reacts to the left
hand only through the cross-attention, and loss/backward/sampling run inside
`GaussianDiffusion1D_piano2pose`.

## Seeded fusion ablation (Dec 23)

`two_stream_unet.py` holds every two-stream variant in one class (`--variant` in `run_variant.py`):
`self` (control, no exchange), `cross` (= December HCAA), `gated` (control + zero-initialised gated
cross-attention), `s2cdiff` (S2C's published differential attention, per-hand projections).
Parameters at our size: baseline 273.6 M, self/cross 307.2 M, gated 324.0 M, s2cdiff 365.9 M.

Changes to the protocol, and why:
* `--seed`: the December comparison had one run per model, so seed variation was unknown.
* All runs are evaluated at the same pre-chosen step (`final_state.pt`, iteration 19999). The
  official script keeps only the lowest-validation checkpoint, but that validation loss comes from
  a few randomly sampled batches (Self picked step 8000, HCAA 14000).
* `--no_singleton_mask`: `Unet1D.set_xcond` applies a periodic causal mask only when the batch has
  one sample, i.e. at test time but never in training. Tested on the December checkpoints with
  identical noise (`predict_batched.py --singleton_mask`, `seeds/check_mask.slurm`,
  `seeds/verify_mask.py`): the condition changes by ~1% and every metric by at most 0.01, so it is
  negligible. Seeded runs are predicted without it, by `predict_batched.py` (stage 1 per clip as before).
* Stage 1 stays `m2f_posi_tf4` for every run.

```bash
cd $VSC_SCRATCH/PianoMotion10M && python $REPO/model2/run_variant.py --variant gated --check_patch train_diffusion.py
cd $REPO/model2/seeds && bash submit_seeds.sh self:1 cross:1 gated:1     # then the next waves
```
Each run writes `$VSC_SCRATCH/m2_seed_preds/<variant>_s<seed>_final_nomask/` (197 test clips,
same order as `cache_m2_hcaa`) with `diag_hands.csv` (per-hand wrist-orientation diagnostics).
