#!/bin/bash -l
# Effect of the denoiser's batch-1 mask, isolated: the December HCAA (iter 14000) and Self
# (iter 8000) checkpoints, all 197 test clips, batched sampler with IDENTICAL sampling noise,
# once with the mask applied to every clip (as the December per-clip predictions) and once
# without (as in training). ~4 x 6 min.
#   sbatch check_mask.slurm
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_h100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 01:00:00
#SBATCH -J m2mask
#SBATCH -o m2mask_%j.log
set -eo pipefail
REPO=${REPO:-$VSC_DATA/dl_hcaa}
P=$VSC_SCRATCH/m2_seed_preds
DATA=/scratch/leuven/395/vsc39592/pianomotion_8020
cd $VSC_SCRATCH/PianoMotion10M
module load cluster/wice/gpu_h100 PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
for spec in cross:m2_hcaa:14000 self:m2_selfattn:8000; do
  IFS=: read v run it <<< "$spec"
  L=$VSC_SCRATCH/m2_logs/$run
  CK=$(ls $L | grep "^piano2pose-iter=$it-.*\.ckpt$")
  for m in mask nomask; do
    F=""; [ $m = mask ] && F="--singleton_mask"
    python $REPO/model2/run_variant.py --variant $v $REPO/model2/predict_batched.py \
      --exp_path $L --ckpt "$CK" --data_root $DATA --out $P/dec_${v}_it${it}_batched_$m $F
  done
done
python $REPO/model2/diag_hands.py --run cross_mask 0 $P/dec_cross_it14000_batched_mask \
  --run cross_nomask 0 $P/dec_cross_it14000_batched_nomask --run self_mask 0 $P/dec_self_it8000_batched_mask \
  --run self_nomask 0 $P/dec_self_it8000_batched_nomask --out $P/diag_mask.csv
python $REPO/model2/diag_summary.py $P/diag_mask.csv --compare cross_nomask:cross_mask self_nomask:self_mask \
  cross_mask:self_mask cross_nomask:self_nomask --out $P/diag_mask.md
