#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 24:00:00
#SBATCH -o m2s_posi_%j.log

cd $VSC_DATA/PianoMotion10M
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH

python train.py --experiment_name m2s_posi \
--data_root /scratch/leuven/395/vsc39592/pianomotion_8020 \
--wav2vec_path checkpoints/hubert-base-ls960 \
--bs_dim 6 --feature_dim 512 --encoder_type transformer --num_layer 2 --latest_layer tanh \
--train_sec 8 --fps 30 --max_seq_len 5000 --adjust --is_random \
--batch_size 16 --gpu0_bs 16 --valid_batch_size 4 --lr 2e-5 \
--iterations 10000 --check_val_every_n_iteration 1000 --save_every_n_iteration 1000
