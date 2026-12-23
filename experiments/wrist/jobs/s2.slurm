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
# only --piano2posi_path differs.     RUN=c05_lr_velmask_amp1_s0 sbatch s2.slurm
# Resubmitting with the same RUN resumes training from the last checkpoint.
set -eo pipefail
cd $SLURM_SUBMIT_DIR; source env.sh
: ${RUN:?set RUN=<run folder name in $OUT/runs>}
W=$SLURM_SUBMIT_DIR/..
POSI=$OUT/s2/posi_$RUN; LOGS=$OUT/s2/logs; PRED=$OUT/s2/pred_$RUN
[ -f $POSI/args.txt ] || python $W/export_posi.py --run $OUT/runs/$RUN --orig $S/m2f_posi_tf4 --out $POSI
cat $POSI/SOURCE.txt
cd $PM10M
RESUME=""; ls $LOGS/s2_$RUN/*.ckpt >/dev/null 2>&1 && RESUME="--continue_train"
python $W/../ablation/run_variant.py --variant baseline train_diffusion.py --experiment_name s2_$RUN --logdir $LOGS $RESUME \
  --data_root $DATA --feat_root $FEAT --freeze_audio --piano2posi_path $POSI \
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
python cache_predictions_m2.py --exp_path $LOGS/s2_$RUN --ckpt $CK --data_root $DATA \
  --mode test --n_clips 197 --out $PRED 2>&1 | tail -3
python - $PRED $S/cache_m2_hcaa <<'PY'
import json, sys
ids = lambda p: [x['clip'] for x in json.load(open(p + '/splits.json'))['test']]
a, b = ids(sys.argv[1]), ids(sys.argv[2])
print('clips', len(a), 'same order as cache_m2_hcaa:', a == b)
PY
ls $PRED | wc -l
