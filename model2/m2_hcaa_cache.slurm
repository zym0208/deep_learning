#!/bin/bash -l
# Test-set predictions of Model 2 + HCAA in the shared npz format, then Parnia's eval:
#   C=$(sbatch --parsable m2_hcaa_cache.slurm | cut -d';' -f1)
#   cd $VSC_DATA/S2C && sbatch --dependency=afterok:$C eval_job.slurm $VSC_DATA/cache_m2_hcaa Model2_HCAA
# Uses Parnia's cache_predictions_m2.py (copy it into $PM10M) with the HCAA U-Net swapped in.
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_a100_debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 01:00:00
#SBATCH -o m2_hcaa_cache_%j.log

PM10M=${PM10M:-/scratch/leuven/395/vsc39592/shared_yumin/PianoMotion10M}
LOGDIR=${LOGDIR:-$VSC_SCRATCH/m2_logs}
REPO=${REPO:-$VSC_DATA/deep_learning}
DATA=${DATA:-/scratch/leuven/395/vsc39592/pianomotion_8020}

cd $PM10M
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH

python $REPO/model2/run_variant.py --variant hcaa cache_predictions_m2.py --exp_path $LOGDIR/m2_hcaa \
  --data_root $DATA --mode test --n_clips 197 --out $VSC_DATA/cache_m2_hcaa
