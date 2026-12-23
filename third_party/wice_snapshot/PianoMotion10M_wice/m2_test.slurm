#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_a100_debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 00:59:00
#SBATCH -o m2_test_%j.log

cd $VSC_DATA/PianoMotion10M
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH

python train_diffusion.py --experiment_name m2_test \
--pretrained_dir checkpoints/diffusion_posiguide_hubertbase_tf2 \
--wav2vec_path checkpoints/hubert-base-ls960 \
--data_root /scratch/leuven/395/vsc39592/pianomotion \
--is_random --adjust --batch_size 2 --valid_batch_size 2 --lr 1e-6 \
--iterations 101 --check_val_every_n_iteration 100 --save_every_n_iteration 100
