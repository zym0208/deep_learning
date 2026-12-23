#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -J wrist_frag
#SBATCH -o wrist_frag_%j.log
# Writes $VSC_SCRATCH/ueval/registry.d/wrist.json for the final shared evaluation.
#   sbatch --dependency=afterany:<s2 A>:<s2 B>:<oracle> fragment.slurm
set -eo pipefail
cd $SLURM_SUBMIT_DIR; source env.sh
python ../fragment.py --out_root $OUT --s $S --frag $VSC_SCRATCH/ueval/registry.d/wrist.json
