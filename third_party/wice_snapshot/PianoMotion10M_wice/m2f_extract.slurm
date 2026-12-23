#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 12:00:00
#SBATCH -o m2f_extract_%j.log
# 1) frozen HuBERT features for all train/valid/test sequences, 2) 2-iteration smoke tests of
# stage 1 (transformer, GRU, MLP) and stage 2. If anything fails, the jobs that depend on this one never start.
set -e
cd $VSC_DATA/PianoMotion10M
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
DATA=/scratch/leuven/395/vsc39592/pianomotion_8020
FEAT=/scratch/leuven/395/vsc39592/pm_feats_hubert_base
python extract_features.py --data_root $DATA --wav2vec_path checkpoints/hubert-base-ls960 --out $FEAT
du -sh $FEAT
COMMON="--data_root $DATA --wav2vec_path checkpoints/hubert-base-ls960 --feat_root $FEAT --freeze_audio --bs_dim 6 --feature_dim 512 --latest_layer tanh --train_sec 8 --fps 30 --max_seq_len 5000 --adjust --is_random --batch_size 4 --gpu0_bs 4 --valid_batch_size 2 --iterations 2 --check_val_every_n_iteration 1 --save_every_n_iteration 1 --tiny"
for E in "transformer 2" "gru 2" "mlp 1"; do
  set -- $E
  python train.py --experiment_name m2f_smoke_$1 --encoder_type $1 --num_layer $2 $COMMON
done
python train_diffusion.py --experiment_name m2f_smoke_diff --data_root $DATA --feat_root $FEAT \
  --piano2posi_path logs/m2f_smoke_transformer --is_random --adjust --train_sec 8 --bs_dim 96 --xyz_guide \
  --unet_dim 256 --encoder_type transformer --num_layer 4 --batch_size 2 --valid_batch_size 2 --tiny \
  --iterations 2 --check_val_every_n_iteration 1 --save_every_n_iteration 1 --timesteps 10
rm -rf logs/m2f_smoke_*
echo SMOKE TESTS PASSED
