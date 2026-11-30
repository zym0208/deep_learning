#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 06:00:00
#SBATCH -o cache_8020_%j.log
cd $VSC_DATA/S2C
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
python cache_predictions.py --data_root /scratch/leuven/395/vsc39592/pianomotion_8020 \
  --mode test --n_clips 197 --out cache_8020
