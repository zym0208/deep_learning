#!/bin/bash -l
# Within-clip spread of finger angles (raw / <2 Hz / jitter) for every sampling run, against the
# 1000-step reference of the same checkpoint. CPU, a few minutes. Output: $OUTROOT/spread_<fam>.csv
#   cd experiments/sampling_speed && sbatch spread.slurm
#SBATCH -M wice
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 00:30:00
#SBATCH -J spread
#SBATCH -o spread_%j.log
set -eo pipefail
HERE=${HERE:-$SLURM_SUBMIT_DIR}
OUTROOT=${OUTROOT:-$VSC_SCRATCH/speed}
P=$VSC_SCRATCH/m2_seed_preds
module load cluster/wice/batch PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
for spec in hcaa:dec_cross_it14000_batched_nomask self:dec_self_it8000_batched_nomask; do
  IFS=: read fam ref <<< "$spec"
  runs=$(ls -d $OUTROOT/${fam}_*/ 2>/dev/null || true)
  [ -z "$runs" ] && continue
  python $HERE/spread.py --out $OUTROOT/spread_$fam.csv --ref $P/$ref $runs
done
ls -la $OUTROOT/spread_*.csv
