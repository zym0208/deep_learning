#!/bin/bash
# Submit training + dependent prediction for a list of runs, e.g.
#   bash submit_seeds.sh self:1 cross:1 gated:1          # wave 1
#   bash submit_seeds.sh self:2 cross:2 gated:2 baseline:1 baseline:2
#   bash submit_seeds.sh self:3 cross:3 gated:3 baseline:3 s2cdiff:1 s2cdiff:2
# Mask effect on one run (after cross_s1 is trained):
#   sbatch -J pr_cross_s1_mask --export=ALL,VARIANT=cross,SEED=1,MASK=1 predict_run.slurm
# Run from this folder on a wICE login node. First check the patches once:
#   cd $VSC_SCRATCH/PianoMotion10M && python $VSC_DATA/deep_learning_git/model2/run_variant.py \
#       --variant gated --check_patch train_diffusion.py
set -e
cd "$(dirname "$0")"
for run in "$@"; do
  v=${run%%:*}; s=${run##*:}
  t=$(sbatch --parsable -J "tr_${v}_s${s}" --export=ALL,VARIANT=$v,SEED=$s train_run.slurm)
  t=${t%%;*}
  p=$(sbatch --parsable -J "pr_${v}_s${s}" --dependency=afterok:$t --kill-on-invalid-dep=yes \
        --export=ALL,VARIANT=$v,SEED=$s predict_run.slurm)
  echo "$v seed $s: train $t, predict ${p%%;*}"
done
