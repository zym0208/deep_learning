#!/bin/bash -l
# Sampling-speed study on Model 2 + HCAA (December checkpoint), one array task per group of grid_hcaa.txt:
#   sbatch --array=0-3 speed_hcaa.slurm          (task 2 and 3 are the few-step grid, 0 and 1 the 1000-step references)
# Each grid line predicts the 197 test clips into $OUTROOT/hcaa_<sampler>_<spacing>_<steps>_s<seed>[_<amp>]
# and writes timing.json there. Then: python make_registry.py (adds the entries to the evaluation).
#SBATCH -M wice
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -p gpu_h100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 02:30:00
#SBATCH -J speed_hcaa
#SBATCH -o speed_hcaa_%A_%a.log
set -eo pipefail
HERE=${HERE:-$SLURM_SUBMIT_DIR}
PM10M=${PM10M:-$VSC_SCRATCH/PianoMotion10M}
EXP=${EXP:-$VSC_SCRATCH/m2_logs/m2_hcaa}
DATA=${DATA:-/scratch/leuven/395/vsc39592/pianomotion_8020}
OUTROOT=${OUTROOT:-$VSC_SCRATCH/speed}
TASK=${SLURM_ARRAY_TASK_ID:-${TASK:-2}}
module load cluster/wice/gpu_h100 PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
CK=$(ls "$EXP" | grep '^piano2pose-iter=14000-.*\.ckpt$' | head -1)
test -n "$CK"
cd "$PM10M"
nvidia-smi --query-gpu=name --format=csv,noheader
grep -v '^#' "$HERE/grid_hcaa.txt" | awk -v t="$TASK" '$1==t' | while read -r _ SAMPLER STEPS SPACING SEED AMP; do
  TAG=hcaa_${SAMPLER}_${SPACING}_${STEPS}_s${SEED}; [ "$AMP" != none ] && TAG=${TAG}_${AMP}
  OUT=$OUTROOT/$TAG
  if [ -f "$OUT/timing.json" ] && [ "$(ls "$OUT" | grep -c '_s2c.npz$')" -ge 197 ]; then echo "done already: $TAG"; continue; fi
  echo "=== $TAG ($(date +%H:%M))"
  python "$HERE/run_fast.py" --sampler "$SAMPLER" --steps "$STEPS" --spacing "$SPACING" --sample_seed "$SEED" --amp "$AMP" -- \
    --variant cross --no_singleton_mask cache_predictions_m2.py \
    --exp_path "$EXP" --ckpt "$CK" --data_root "$DATA" --mode test --n_clips 197 --out "$OUT" 2>&1 | grep -v "sampling loop" | tail -4 || echo "FAILED $TAG"
  echo "$CK" > "$OUT/checkpoint.txt"
done
