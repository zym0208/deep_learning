#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 10:00:00
#SBATCH -o ft_real_%j.log

cd $VSC_DATA/S2C
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH

python train_diffusion.py --experiment_name ft_real \
--pretrained_dir checkpoints/s2c/piano2pose --piano2posi_path checkpoints/s2c/piano2posi \
--data_root /scratch/leuven/395/vsc39592/pianomotion_8020 \
--is_random --adjust --xyz_guide --unet_dim 256 --bs_dim 96 --train_sec 8 \
--encoder_type transformer --num_layer 4 --fusion 4 --obj pred_v \
--batch_size 2 --valid_batch_size 2 --lr 1e-5 --iterations 3000 \
--check_val_every_n_iteration 500 --save_every_n_iteration 500
