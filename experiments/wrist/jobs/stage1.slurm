#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_h100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=100G
#SBATCH -t 02:30:00
#SBATCH -J wrist_s1
#SBATCH -o wrist_s1_%A_%a.log
# One line of configs.txt per array task (0-based); its seeds run side by side on the one GPU.
#   sbatch --array=0-16 --dependency=afterok:<prep job> stage1.slurm
set -eo pipefail
cd $SLURM_SUBMIT_DIR; source env.sh
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" configs.txt)
NAME=${LINE%%|*}; REST=${LINE#*|}; SEEDS=${REST%%|*}; ARGS=${REST#*|}
ARGS=${ARGS//POSI_CKPT/$POSI_CKPT}; ARGS=${ARGS//POSI7000/$POSI7000}
echo "config $NAME seeds [$SEEDS] args [$ARGS]"; nvidia-smi -L
mkdir -p $OUT/runs
for s in $SEEDS; do
  python ../train_wrist.py --cache $OUT/cache --out $OUT/runs/${NAME}_s$s --seed $s $ARGS > $OUT/runs/${NAME}_s$s.log 2>&1 &
done
wait
for s in $SEEDS; do echo "== $NAME s$s"; tail -2 $OUT/runs/${NAME}_s$s.log | cut -c1-400; done
