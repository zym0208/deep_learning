#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -J wrist_prep_test
#SBATCH -o wrist_prep_test_%j.log
# Test cache for the 197 shared test clips (cache_m2_hcaa/splits.json) in a NEW folder
# $OUT/cache_test; the train/valid cache in $OUT/cache is not touched.
set -eo pipefail
cd $SLURM_SUBMIT_DIR; source env.sh
python ../prep_wrist.py --data_root $DATA --feat_root $FEAT --cache_dir $S/cache_8020 \
  --splits $S/cache_m2_hcaa/splits.json --out $OUT/cache_test --phases test --workers 14
echo "== MIDI layout check"
ls $DATA/midi | head -3; echo "uploader folders: $(ls $DATA/midi | wc -l)"
echo "mid files: $(find -L $DATA/midi -name '*.mid' | wc -l), at depth 2 (per video): $(find -L $DATA/midi -mindepth 2 -maxdepth 2 -name '*.mid' | wc -l)"
python - $DATA <<'PY'
import sys, os
root = sys.argv[1]
for ph in ("train", "valid", "test"):
    vids = [l.split() for l in open(f"{root}/{ph}.txt") if l.strip()]
    have = sum(os.path.exists(f"{root}/midi/{u}/{v}.mid") or os.path.isdir(f"{root}/midi/{u}/{v}") for u, v in vids)
    print(ph, "videos with MIDI:", have, "/", len(vids))
PY
