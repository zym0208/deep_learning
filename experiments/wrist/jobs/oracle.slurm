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
#SBATCH -J wrist_oracle
#SBATCH -o wrist_oracle_%j.log
# Stage 2 of pick A, sampled with the video's own wrist track as guide (upper bound), then the
# registry fragment for the shared evaluation.   sbatch --dependency=afterok:<s2 A> oracle.slurm
set -eo pipefail
cd $SLURM_SUBMIT_DIR; source env.sh
W=$SLURM_SUBMIT_DIR/..
RUN=$(cat $OUT/s2/pick_A.txt); CK=$(sed 's/.*: //' $OUT/s2/selected_$RUN.txt)
[ -f $OUT/s2/posi_$RUN/CQT ] && export WRIST_CQT=1
cd $PM10M
python $W/guide_oracle.py cache_predictions_m2.py --exp_path $OUT/s2/logs/s2_$RUN --ckpt $CK \
  --data_root $DATA --mode test --n_clips 197 --out $OUT/s2/pred_oracle_A 2>&1 | tail -3
ls $OUT/s2/pred_oracle_A | wc -l
