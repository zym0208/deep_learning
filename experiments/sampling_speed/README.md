# Faster sampling without retraining

The live demo spent ~148 s on 8 s of audio on an RTX 3060 laptop, almost all of it in the 1000
ancestral DDPM steps of the pose diffusion model. Here the trained models are sampled with fewer
network evaluations (NFE) and every setting is scored by the unified evaluation, so the report can
show quality against steps and time.

- `samplers.py`: respaced DDPM, DDIM and DPM-Solver++(2M) around one `denoise(x_t, t) -> x0` function; three timestep spacings (official DDIM grid, uniform down to t = 0, uniform in log-SNR). The official `ddim_sample` is not usable as it is (it never calls `set_xcond`; S2C has no DDIM path).
- `run_fast.py`: runs `cache_predictions_m2.py` (through `model2/run_variant.py`) or S2C's `cache_predictions.py` with a chosen sampler, the same initial noise per clip for every sampler, and CUDA-synchronised timing per clip (`timing.json`).
- `grid_hcaa.txt`, `speed_hcaa.slurm`: Model 2 + HCAA, December checkpoint (iter 14000), train-consistent inference (`--no_singleton_mask`): two 1000-step references (sampling seeds 0 and 1) and the few-step grid.
- `grid_s2c.txt`, `speed_s2c.slurm`: S2C pretrained; its 1000-step reference is the existing `cache_8020`.
- `bench_local.py`: denoising time per sampler on a local GPU (the RTX 3060 laptop of the demo); random weights unless `--ckpt`, stage 1 not included.
- `make_registry.py`: adds the finished runs (with steps and seconds per clip) to a copy of the evaluation registry; then `REG=models_speed.json sbatch eval.slurm` in `../unified_eval`.
- Toy check (`tests/test_sampling_speed.py`): with the exact denoiser of a Gaussian toy problem, every solver on the official 10-step grid returns samples with about half the data's standard deviation; DPM-Solver++(2M) with log-SNR spacing is exact from ~15 steps. Pose data normalised by π have a similarly small spread, so too few steps should show up as reduced finger speed in the evaluation.

## Without a free GPU (24 Dec): fast_batched.py

`fast_batched.py` runs stage 1 once per clip (batch 1, as in December) and keeps it in memory, then
every sampler setting only costs its denoiser calls, batched. x_T of clip k is drawn on the CPU from
seed (sample_seed, k), so results do not depend on batch size or device.

- `speed_cpu.slurm` (batch partition, 36 cores): quality runs of grid tasks 2,3 on all 197 clips,
  then CPU seconds per clip at batch 1 (laptop without GPU).
- `speed_timing_gpu.slurm` (gpu_a100_debug by default, ~15 min): GPU seconds per clip at batch 1 for
  every setting incl. 1000-step official, on 6 clips (first = warm-up), and the bf16 quality run.
- Reference: the finished `m2_seed_preds/dec_cross_it14000_batched_nomask` (same checkpoint, no mask,
  1000 ancestral steps); `make_registry.py --reference` adds it as "official-official-1000".
Seconds come from `OUTROOT/timing/<tag>__gpu.json` (else `__cpu.json`).
