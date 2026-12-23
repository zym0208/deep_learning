#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=36
#SBATCH --mem=120G
#SBATCH -t 03:00:00
#SBATCH -J wrist_prep
#SBATCH -o wrist_prep_%j.log
# Builds $OUT/cache (features, wrist labels, CQT and MIDI pitch inputs) for train/valid/test.
set -eo pipefail
cd $SLURM_SUBMIT_DIR; source env.sh
python -c "import librosa, mido; print('librosa', librosa.__version__)" || python -m pip install --user -q librosa mido
mkdir -p $OUT
python ../prep_wrist.py --data_root $DATA --feat_root $FEAT --cache_dir $S/cache_8020 --out $OUT/cache --workers 34
ls -la $OUT/cache; du -sh $OUT/cache
