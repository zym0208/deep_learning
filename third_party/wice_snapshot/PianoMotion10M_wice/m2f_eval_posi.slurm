#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 01:00:00
#SBATCH -o m2f_eval_posi_%j.log
# Decoder comparison table -> $VSC_DATA/S2C/decoder_table.md
cd $VSC_DATA/PianoMotion10M
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
DATA=/scratch/leuven/395/vsc39592/pianomotion_8020
FEAT=/scratch/leuven/395/vsc39592/pm_feats_hubert_base
python eval_posi.py --exps logs/m2f_posi_tf4 logs/m2f_posi_tf2 logs/m2f_posi_gru logs/m2f_posi_mlp \
  --data_root $DATA --out $VSC_DATA/S2C/decoder_table.md
