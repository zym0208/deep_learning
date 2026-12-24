#!/bin/bash -l
# Sampling-speed study on S2C pretrained (dual-hand). Needs the S2C folder used for cache_8020
# (S2C code with s2c_tools fixes and s2c_tools/cache_predictions.py, checkpoints/s2c/...):
#   S2CDIR=/path/to/S2C sbatch --array=0-1 speed_s2c.slurm
#SBATCH -M wice
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -p gpu_h100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 02:30:00
#SBATCH -J speed_s2c
#SBATCH -o speed_s2c_%A_%a.log
set -eo pipefail
HERE=${HERE:-$SLURM_SUBMIT_DIR}
S2CDIR=${S2CDIR:?set S2CDIR to the S2C folder that produced cache_8020}
DATA=${DATA:-/scratch/leuven/395/vsc39592/pianomotion_8020}
OUTROOT=${OUTROOT:-$VSC_SCRATCH/speed}
TASK=${SLURM_ARRAY_TASK_ID:-${TASK:-0}}
# N_CLIPS=12 with task 1 = timing-only run of the 1000-step sampler (the quality reference is cache_8020)
module load ${GPUMOD:-cluster/wice/gpu_h100} PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
cd "$S2CDIR"
grep -v '^#' "$HERE/grid_s2c.txt" | awk -v t="$TASK" '$1==t' | while read -r _ SAMPLER STEPS SPACING SEED AMP; do
  TAG=s2c_${SAMPLER}_${SPACING}_${STEPS}_s${SEED}; [ "$AMP" != none ] && TAG=${TAG}_${AMP}
  OUT=$OUTROOT/$TAG
  if [ -f "$OUT/timing.json" ] && [ "$(ls "$OUT" | grep -c '_s2c.npz$')" -ge 197 ]; then echo "done already: $TAG"; continue; fi
  echo "=== $TAG ($(date +%H:%M))"
  python "$HERE/run_fast.py" --family s2c --sampler "$SAMPLER" --steps "$STEPS" --spacing "$SPACING" --sample_seed "$SEED" --amp "$AMP" -- \
    cache_predictions.py --data_root "$DATA" --mode test --n_clips "${N_CLIPS:-197}" --out "$OUT" 2>&1 | grep -v "sampling loop" | tail -4 || echo "FAILED $TAG"
done
