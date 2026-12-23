#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_a100_debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH -t 01:00:00
#SBATCH -o m2f_pdbg_%j.log
# Stage 1 (position predictor) on frozen HuBERT features. Args: <experiment name> <decoder> <layers>
#   sbatch m2f_posi.slurm m2f_posi_tf4 transformer 4
cd $VSC_DATA/PianoMotion10M
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
DATA=/scratch/leuven/395/vsc39592/pianomotion_8020
FEAT=/scratch/leuven/395/vsc39592/pm_feats_hubert_base
python train.py --experiment_name $1 --encoder_type $2 --num_layer $3 \
  --data_root $DATA --wav2vec_path checkpoints/hubert-base-ls960 --feat_root $FEAT --freeze_audio \
  --bs_dim 6 --feature_dim 512 --latest_layer tanh \
  --train_sec 8 --fps 30 --max_seq_len 5000 --adjust --is_random \
  --batch_size 16 --gpu0_bs 16 --valid_batch_size 4 --lr 2e-5 \
  --iterations 10000 --check_val_every_n_iteration 1000 --save_every_n_iteration 1000 $4
