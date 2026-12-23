#!/bin/bash
# Replace pending prediction jobs with the current predict_run.slurm (batched sampler), keeping
# the dependency on the already-submitted training job:
#   bash resubmit_predict.sh self:1:63336086:63336087 cross:1:63336088:63336089 ...
# (variant:seed:train_job:old_predict_job; the old prediction job is cancelled first)
set -e
cd "$(dirname "$0")"
for run in "$@"; do
  IFS=: read v s t old <<< "$run"
  [ -n "$old" ] && scancel -M wice "$old" || true
  p=$(sbatch --parsable -J "pr_${v}_s${s}" --dependency=afterok:$t --kill-on-invalid-dep=yes \
        --export=ALL,VARIANT=$v,SEED=$s predict_run.slurm)
  echo "$v seed $s: train $t, predict ${p%%;*} (replaces $old)"
done
