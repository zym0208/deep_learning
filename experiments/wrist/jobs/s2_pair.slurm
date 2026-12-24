#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_h100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=120G
#SBATCH -t 06:00:00
#SBATCH -J wrist_s2pair
#SBATCH -o wrist_s2pair_%j.log
# Stage 2 for pick A and pick B side by side on one GPU, then the oracle-guide sampling of A.
#   sbatch --dependency=afterok:<feat_cqt> s2_pair.slurm      (resubmit to resume)
set -o pipefail
cd $SLURM_SUBMIT_DIR; source env.sh; mkdir -p $OUT/s2
export OMP_NUM_THREADS=4
PICK=A bash s2.slurm > $OUT/s2/s2_A_$SLURM_JOB_ID.log 2>&1 &
sleep 120     # let A finish the shared validation selection first (it holds a lock anyway)
PICK=B bash s2.slurm > $OUT/s2/s2_B_$SLURM_JOB_ID.log 2>&1 &
wait
tail -5 $OUT/s2/s2_A_$SLURM_JOB_ID.log $OUT/s2/s2_B_$SLURM_JOB_ID.log
cat $OUT/s2/selection.json | python -c "import json,sys; d=json.load(sys.stdin); print('A', d['A'], 'B', d['B'])"
bash oracle.slurm > $OUT/s2/oracle_$SLURM_JOB_ID.log 2>&1; tail -3 $OUT/s2/oracle_$SLURM_JOB_ID.log
