#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_h100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -J wrist_s2
#SBATCH -o wrist_s2_%j.log
# Stage 2 retrained on top of a new stage 1 run, then test predictions for the shared evaluation.
# Same command as Parnia's m2f_diff baseline (U-Net 256, 20k iterations, lr 5e-5, batch 8);
# only --piano2posi_path differs.
#   PICK=A sbatch --dependency=afterany:<stage 1 array> s2.slurm   # stage 1 chosen on validation
#   PICK=B ...                                                       # (select_stage1.py: A accuracy, B movement)
#   RUN=c05_lr_velmask_amp1_s0 sbatch s2.slurm                       # a given run
# Resubmitting with the same RUN / PICK resumes training from the last checkpoint.
set -eo pipefail
cd $SLURM_SUBMIT_DIR; source env.sh
W=$SLURM_SUBMIT_DIR/..
mkdir -p $OUT/s2
if [ -z "$RUN" ]; then
  : ${PICK:?set PICK=A or B, or RUN=<run folder in $OUT/runs>}
  ( flock 9; [ -f $OUT/s2/selection.json ] || python $W/select_stage1.py --cache $OUT/cache --runs $OUT/runs --out $OUT/s2 ) 9>$OUT/s2/.select.lock
  [ -f $OUT/s2/pick_$PICK.txt ] || { echo "no pick $PICK (see $OUT/s2/selection.json)"; exit 0; }
  RUN=$(cat $OUT/s2/pick_$PICK.txt)
fi
echo "stage 1 run: $RUN"
POSI=$OUT/s2/posi_$RUN; LOGS=$OUT/s2/logs; PRED=$OUT/s2/pred_$RUN
[ -f $POSI/args.txt ] || python $W/export_posi.py --run $OUT/runs/$RUN --orig $S/m2f_posi_tf4 --out $POSI
cat $POSI/SOURCE.txt
WRAP=""; FEATX=$FEAT
if [ -f $POSI/CQT ]; then           # stage 1 with the CQT input: [HuBERT | CQT] features + posi_cqt.py
  WRAP="$W/posi_cqt.py"; FEATX=$OUT/feat_cqt
  test -f $FEATX/DONE || { echo "missing $FEATX (run feat_cqt.slurm first)"; exit 1; }
fi
echo "features: $FEATX ${WRAP:+(through posi_cqt.py)}"
cd $PM10M
RESUME=""; ls $LOGS/s2_$RUN/*.ckpt >/dev/null 2>&1 && RESUME="--continue_train"
python $WRAP $W/../ablation/run_variant.py --variant baseline train_diffusion.py --experiment_name s2_$RUN --logdir $LOGS $RESUME \
  --data_root $DATA --feat_root $FEATX --freeze_audio --piano2posi_path $POSI \
  --is_random --adjust --train_sec 8 --bs_dim 96 --xyz_guide --unet_dim 256 --encoder_type transformer --num_layer 4 \
  --batch_size 8 --valid_batch_size 4 --lr 5e-5 \
  --iterations 20000 --check_val_every_n_iteration 1000 --save_every_n_iteration 1000
CK=$(python - $LOGS/s2_$RUN <<'PY'
from pathlib import Path
import sys
fs = list(Path(sys.argv[1]).glob('piano2pose-iter=*-val_loss=*.ckpt'))
print(min(fs, key=lambda f: float(f.stem.split('val_loss=')[1])).name)
PY
)
echo "checkpoint (lowest val loss): $CK" | tee $OUT/s2/selected_$RUN.txt
python $WRAP cache_predictions_m2.py --exp_path $LOGS/s2_$RUN --ckpt $CK --data_root $DATA \
  --mode test --n_clips 197 --out $PRED 2>&1 | tail -3
python - $PRED $S/cache_m2_hcaa <<'PY'
import json, sys
ids = lambda p: [x['clip'] for x in json.load(open(p + '/splits.json'))['test']]
a, b = ids(sys.argv[1]), ids(sys.argv[2])
print('clips', len(a), 'same order as cache_m2_hcaa:', a == b)
PY
ls $PRED | wc -l
# registry entry for the shared evaluation (experiments/unified_eval)
NAME="Model 2 + new stage 1 (${PICK:+pick $PICK, }$RUN)"
python - "$NAME" "$PRED" > $OUT/s2/entry_${PICK:-$RUN}.json <<'PY'
import json, sys
print(json.dumps({"name": sys.argv[1], "config": sys.argv[1], "dir": sys.argv[2], "run": 0}))
PY
cat $OUT/s2/entry_${PICK:-$RUN}.json
