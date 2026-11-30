#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH -t 02:00:00
#SBATCH -o eval_%j.log
# Full evaluation of one prediction cache (CPU only).
#   sbatch eval_job.slurm cache_8020 S2C_pretrained
cd $VSC_DATA/S2C
bash run_eval_8020.sh ${1:-cache_8020} ${2:-S2C_pretrained}
python make_table.py > results_table.md
cat results_table.md
