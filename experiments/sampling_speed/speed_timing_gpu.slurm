#!/bin/bash -l
# Sampling-speed study, GPU timing part: seconds per 8-s clip at batch 1 (the live-demo case) for every
# setting of grid_hcaa.txt incl. the 1000-step official sampler, on the first 6 test clips (first one is
# warm-up), plus the quality run of the mixed-precision lines (which need a GPU). About 10-15 minutes.
#   cd experiments/sampling_speed && sbatch speed_timing_gpu.slurm                 (gpu_a100_debug)
#   sbatch -p gpu_h100 --export=ALL,GPUMOD=gpu_h100 speed_timing_gpu.slurm         (on an H100)
#SBATCH -M wice
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -p gpu_a100_debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 00:45:00
#SBATCH -J speed_time
#SBATCH -o speed_time_%j.log
set -eo pipefail
HERE=${HERE:-$SLURM_SUBMIT_DIR}
REPO=${REPO:-$(cd "$HERE/../.." && pwd)}
PM10M=${PM10M:-$VSC_SCRATCH/PianoMotion10M}
EXP=${EXP:-$VSC_SCRATCH/m2_logs/m2_hcaa}
DATA=${DATA:-/scratch/leuven/395/vsc39592/pianomotion_8020}
OUTROOT=${OUTROOT:-$VSC_SCRATCH/speed}
GPUMOD=${GPUMOD:-gpu_a100}
module load cluster/wice/$GPUMOD PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
cd "$PM10M"
nvidia-smi --query-gpu=name --format=csv,noheader
RUN="python -u $REPO/model2/run_variant.py --variant cross --no_singleton_mask $HERE/fast_batched.py
     --exp_path $EXP --ckpt piano2pose-iter=14000-*.ckpt --data_root $DATA --outroot $OUTROOT --device cuda
     --grid $HERE/grid_hcaa.txt"
echo "=== GPU timing ($(date +%H:%M))"
$RUN --mode timing --tasks 0,2,3 --timing_clips 6
echo "=== mixed-precision quality ($(date +%H:%M))"
$RUN --mode quality --tasks 2 --amp_only || echo "bf16 quality run failed"
ls "$OUTROOT/timing"
