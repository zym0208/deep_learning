#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_h100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -J wrist_pred
#SBATCH -o wrist_pred_%j.log
# Test predictions (197 clips) of every finished stage 1 run -> <run>/pred_test197.npz
#   sbatch --dependency=afterany:<stage 1 array>,afterok:<prep_test> predict.slurm
set -eo pipefail
cd $SLURM_SUBMIT_DIR; source env.sh
python ../predict_test.py --test_cache $OUT/cache_test --runs $OUT/runs
