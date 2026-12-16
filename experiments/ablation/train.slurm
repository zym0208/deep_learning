#!/bin/bash -l
# Model 2 + HCAA (variant 2). Same command as Parnia's m2f_diff baseline (m2f_all.slurm,
# gpu_h100); only the U-Net differs. Stage 1 (m2f_posi_tf4) and HuBERT stay frozen.
#   sbatch m2_selfattn_train.slurm
# If it hits the time limit, submit it again: it resumes from the last checkpoint.
# PM10M is YOUR copy of shared_yumin/PianoMotion10M (with your own mano/MANO_RIGHT.pkl
# linked inside; never put MANO in the shared folder).
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_h100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 03:00:00
#SBATCH -o m2_selfattn_train_%j.log

PM10M=${PM10M:-$VSC_SCRATCH/PianoMotion10M}
LOGDIR=${LOGDIR:-$VSC_SCRATCH/m2_logs}
REPO=${REPO:-$VSC_DATA/deep_learning_git}
POSI=${POSI:-/scratch/leuven/395/vsc39592/shared_yumin/m2f_posi_tf4}
FEAT=${FEAT:-/scratch/leuven/395/vsc39592/pm_feats_hubert_base}
DATA=${DATA:-/scratch/leuven/395/vsc39592/pianomotion_8020}

set -eo pipefail
cd $PM10M
RESUME=""; ls $LOGDIR/m2_selfattn/*.ckpt >/dev/null 2>&1 && RESUME="--continue_train"
module load cluster/wice/gpu_h100 PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH

python $SLURM_SUBMIT_DIR/run_variant.py --variant selfattn train_diffusion.py --experiment_name m2_selfattn --logdir $LOGDIR $RESUME \
  --data_root $DATA \
  --feat_root $FEAT --freeze_audio \
  --piano2posi_path $POSI \
  --is_random --adjust --train_sec 8 --bs_dim 96 --xyz_guide --unet_dim 256 --encoder_type transformer --num_layer 4 \
  --batch_size 8 --valid_batch_size 4 --lr 5e-5 \
  --iterations 20000 --check_val_every_n_iteration 1000 --save_every_n_iteration 1000

test -n "$(find "$LOGDIR/m2_selfattn" -name 'piano2pose-*.ckpt' -print -quit)"
