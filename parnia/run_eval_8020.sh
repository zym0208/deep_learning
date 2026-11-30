#!/bin/bash -l
# Full evaluation on the 8020 test set for one model's prediction cache.
# Run on a compute node (keypress eval needs torch + smplx):
#   bash run_eval_8020.sh cache_8020 S2C_pretrained
#   bash run_eval_8020.sh cache_m2 Model2
DIR=${1:-cache_8020}
NAME=${2:-S2C_pretrained}
SPLIT=/scratch/leuven/395/vsc39592/pianomotion_8020/test.txt
cd $VSC_DATA/S2C
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH

echo "=== motion metrics ($NAME) ==="
python eval_metrics.py --dir $DIR --split_file $SPLIT --mano mano/MANO_RIGHT.pkl \
    --add_hands_mean --name $NAME --out results_8020.csv

echo "=== keypress metric ($NAME) ==="
python $VSC_DATA/dl_repo/tools/keypress_eval.py eval $VSC_DATA/S2C/$DIR \
    --data-root /scratch/leuven/395/vsc39592/pianomotion_8020 --mano-root $VSC_DATA/S2C \
    --variants s2c --splits train val test --json keypress_${NAME}.json 2>&1 | grep -v WARNING

# mean over clips with a good keyboard fit (fit_rms_keys < 1), as used in the report
python - <<EOF
import json, numpy as np
rows = [r for r in json.load(open('keypress_${NAME}.json')) if r['fit_rms_keys'] < 1.0]
print(f"good-fit clips: {len(rows)}")
for v in ('gt', 's2c'):
    print(f"  {v:4s} hit {np.mean([r[v+'_hit'] for r in rows]):.3f}  dist {np.mean([r[v+'_mm'] for r in rows]):.1f} mm")
EOF
