#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=36
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -J wrist_pred_cpu
#SBATCH -o wrist_pred_cpu_%j.log
# CPU version (no GPU needed). Test predictions (197 clips) of every finished stage 1 run -> <run>/pred_test197.npz
#   sbatch --dependency=afterany:<stage 1 array>,afterok:<prep_test> predict.slurm
set -eo pipefail
cd $SLURM_SUBMIT_DIR; source env.sh
export OMP_NUM_THREADS=36
python ../predict_test.py --test_cache $OUT/cache_test --runs $OUT/runs
