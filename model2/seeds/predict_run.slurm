#!/bin/bash -l
# Test-set predictions (197 clips, one per test video, first 8 s) for one seeded run, then the
# per-hand rotation diagnostics. Uses the PRE-CHOSEN final step (final_state.pt, iteration 19999)
# for every run, not the noisy "best validation" checkpoint, and --no_singleton_mask so the
# denoiser runs exactly as in training (see run_variant.py). Sampling noise is seeded (seed 0)
# by cache_predictions_m2.py, the same for every run.
#   sbatch --export=ALL,VARIANT=gated,SEED=1 predict_run.slurm
# CKPT=best uses the lowest-validation checkpoint instead; MASK=1 keeps the singleton mask
# (as in the December predictions); output folder names say which was used.
# PRED=single uses PianoMotion10M's per-clip cache_predictions_m2.py instead of predict_batched.py.
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_h100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 02:00:00
#SBATCH -J m2pred
#SBATCH -o m2pred_%x_%j.log

: "${VARIANT:?}" "${SEED:?}"
PM10M=${PM10M:-$VSC_SCRATCH/PianoMotion10M}
LOGDIR=${LOGDIR:-$VSC_SCRATCH/m2_logs/seeds}
REPO=${REPO:-$VSC_DATA/deep_learning_git}
DATA=${DATA:-/scratch/leuven/395/vsc39592/pianomotion_8020}
PREDROOT=${PREDROOT:-$VSC_SCRATCH/m2_seed_preds}
SHARED=/scratch/leuven/395/vsc39592/shared_yumin
CKPT=${CKPT:-final}
MASK=${MASK:-0}
NAME=${VARIANT}_s${SEED}
L=$LOGDIR/$NAME

set -eo pipefail
cd "$PM10M"
module load cluster/wice/${GPUMOD:-gpu_h100} PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
head -1 "$L/variant.txt" | grep -qx "$VARIANT"
if [ "$CKPT" = final ]; then
  CK=final_state.pt; test -f "$L/$CK"
else
  CK=$(ls "$L" | grep '^piano2pose-iter=.*\.ckpt$' | awk -F'val_loss=' '{print $2" "$0}' | sort -g | head -1 | cut -d' ' -f2)
fi
FLAG=""; TAG=$CKPT; [ "$MASK" = 0 ] && FLAG="--no_singleton_mask" && TAG=${TAG}_nomask
OUT=$PREDROOT/${NAME}_$TAG
echo "predict $NAME with $CK ($TAG) -> $OUT"
if [ "$MASK" = 0 ] && [ "${PRED:-batched}" = batched ]; then
  # batched sampler (~20x faster); stage 1 per clip as before; falls back to the per-clip script
  python "$REPO/model2/run_variant.py" --variant "$VARIANT" "$REPO/model2/predict_batched.py" \
    --exp_path "$L" --ckpt "$CK" --data_root "$DATA" --out "$OUT" \
  || { echo "batched prediction failed, falling back to cache_predictions_m2.py"; BATCHED_FAILED=1; }
fi
if [ "$MASK" != 0 ] || [ "${PRED:-batched}" != batched ] || [ -n "$BATCHED_FAILED" ]; then
  python "$REPO/model2/run_variant.py" --variant "$VARIANT" $FLAG cache_predictions_m2.py \
    --exp_path "$L" --ckpt "$CK" --data_root "$DATA" --mode test --n_clips 197 --out "$OUT"
fi
echo "$CK" > "$OUT/checkpoint.txt"

# same 197 clips, same order as the December caches
python - "$OUT" "$SHARED/cache_m2_hcaa" <<'PY'
import json, sys
ids = lambda d: [x['clip'] for x in json.load(open(d + '/splits.json'))['test']]
a, b = ids(sys.argv[1]), ids(sys.argv[2])
assert a == b and len(set(a)) == 197, (len(a), len(b))
print('197 clips, same order as cache_m2_hcaa')
PY
python "$REPO/model2/diag_hands.py" --run "$VARIANT" "$SEED" "$OUT" \
  --out "$OUT/diag_hands.csv"
