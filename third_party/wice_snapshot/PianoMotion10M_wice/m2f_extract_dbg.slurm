#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_a100_debug
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH -c 4
#SBATCH --mem=28000M
#SBATCH --gpus-per-node=1
#SBATCH -t 01:00:00
#SBATCH -o m2f_xdbg_%j.log
set -e
cd $VSC_DATA/PianoMotion10M
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
DATA=/scratch/leuven/395/vsc39592/pianomotion_8020
FEAT=/scratch/leuven/395/vsc39592/pm_feats_hubert_base
python extract_features.py --data_root $DATA --wav2vec_path checkpoints/hubert-base-ls960 --out $FEAT --splits valid test train
du -sh $FEAT
find $FEAT -type f | wc -l
