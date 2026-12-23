#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_a100_debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH -t 01:00:00
#SBATCH -o m2f_ddbg_%j.log
# Stage 2 (position-guided diffusion gesture generator) on frozen HuBERT features,
# guided by the main stage 1 model (transformer, 4 layers = official Base).
cd $VSC_DATA/PianoMotion10M
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
DATA=/scratch/leuven/395/vsc39592/pianomotion_8020
FEAT=/scratch/leuven/395/vsc39592/pm_feats_hubert_base
python train_diffusion.py --experiment_name m2f_diff \
  --data_root $DATA --feat_root $FEAT --freeze_audio \
  --piano2posi_path logs/m2f_posi_tf4 \
  --is_random --adjust --train_sec 8 --bs_dim 96 --xyz_guide --unet_dim 256 --encoder_type transformer --num_layer 4 \
  --batch_size 8 --valid_batch_size 4 --lr 5e-5 \
  --iterations 20000 --check_val_every_n_iteration 1000 --save_every_n_iteration 1000 $1
