#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=36
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -J wrist_featcqt
#SBATCH -o wrist_featcqt_%j.log
# [HuBERT | CQT] feature folder for stage 2 with a CQT stage 1 (about 11 GB in $OUT/feat_cqt).
set -eo pipefail
cd $SLURM_SUBMIT_DIR; source env.sh
python ../make_feat_cqt.py --data_root $DATA --feat_root $FEAT --out $OUT/feat_cqt --workers 34
touch $OUT/feat_cqt/DONE; du -sh $OUT/feat_cqt
