#!/bin/bash -l
# Model 2 + HCAA (variant 2). Same settings as Parnia's baseline m2s_diff.slurm; only the U-Net differs.
# gpu_a100 does not start before the deadline for our account, so this runs as 1-hour
# gpu_a100_debug pieces; submit the same script again after each piece (it resumes):
#   POSI=... sbatch m2_hcaa_train.slurm
#   POSI=... sbatch --dependency=afterany:<previous job id> m2_hcaa_train.slurm
# Needs: a PianoMotion10M code folder ($PM10M) with checkpoints/hubert-base-ls960, and read access
# to Parnia's trained stage 1 ($POSI). Stage 1 (piano2posi, incl. HuBERT) stays frozen here.
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_a100_debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 01:00:00
#SBATCH -o m2_hcaa_train_%j.log

PM10M=${PM10M:-/scratch/leuven/395/vsc39592/shared_yumin/PianoMotion10M}
LOGDIR=${LOGDIR:-$VSC_SCRATCH/m2_logs}
REPO=${REPO:-$VSC_DATA/deep_learning}
POSI=${POSI:?set POSI to Parnia's trained stage-1 folder (m2s_posi)}
DATA=${DATA:-/scratch/leuven/395/vsc39592/pianomotion_8020}

cd $PM10M
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH

python $REPO/model2/run_variant.py --variant hcaa train_diffusion.py --experiment_name m2_hcaa --logdir $LOGDIR --continue_train \
  --data_root $DATA \
  --wav2vec_path checkpoints/hubert-base-ls960 \
  --piano2posi_path $POSI \
  --is_random --adjust --train_sec 8 --bs_dim 96 --xyz_guide --unet_dim 256 --encoder_type transformer --num_layer 4 \
  --batch_size 8 --valid_batch_size 4 --lr 5e-5 \
  --iterations 20000 --check_val_every_n_iteration 1000 --save_every_n_iteration 1000
