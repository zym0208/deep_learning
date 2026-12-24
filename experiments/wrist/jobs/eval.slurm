#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -J wrist_eval
#SBATCH -o wrist_eval_%j.log
# Stage 1 tables: all finished runs + S2C + original Model 2 stage 1 + baselines.
#   sbatch --dependency=afterok:<predict> eval.slurm
set -eo pipefail
cd $SLURM_SUBMIT_DIR; source env.sh
for MODE in deployed nomask; do
python ../eval_wrist.py --wc $OUT/cache --test_wc $OUT/cache_test --cache_dir $S/cache_m2_hcaa --runs $OUT/runs --mode $MODE \
  --system "S2C (pretrained)=$S/cache_8020" --system "Model 2 stage 1 (original, cached)=$S/cache_m2_hcaa" \
  --ref c00_orig --out $OUT/report_$MODE
done
python ../curves.py --runs $OUT/runs --out $OUT/report_deployed || true
