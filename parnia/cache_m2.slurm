#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 06:00:00
#SBATCH -o cache_m2_%j.log
# Model 2 predictions on the 197 8020-test videos. Submit only after m2s_diff has finished.
cd $VSC_DATA/PianoMotion10M
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
python cache_predictions_m2.py --exp_path logs/m2s_diff \
  --data_root /scratch/leuven/395/vsc39592/pianomotion_8020 \
  --mode test --n_clips 197 --out $VSC_DATA/S2C/cache_m2
