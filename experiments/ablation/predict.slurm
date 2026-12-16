#!/bin/bash -l
#SBATCH -M wice
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -p gpu_h100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 02:00:00
#SBATCH -J self_pred
#SBATCH -o predict_%j.log
set -eo pipefail
umask 077
D=$SLURM_SUBMIT_DIR
L=$VSC_SCRATCH/m2_logs/m2_selfattn
cd "$VSC_SCRATCH/PianoMotion10M"
module load cluster/wice/gpu_h100 PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
test "$(cat "$L/variant.txt")" = selfattn
CK=$(python - "$L" <<'PY'
from pathlib import Path
import sys
fs=list(Path(sys.argv[1]).glob('piano2pose-iter=*-val_loss=*.ckpt'))
print(min(fs,key=lambda f:float(f.stem.split('val_loss=')[1])).name)
PY
)
echo "$CK" > "$D/selected.txt"
python "$D/run_variant.py" --variant selfattn cache_predictions_m2.py --exp_path "$L" --ckpt "$CK" --data_root /scratch/leuven/395/vsc39592/pianomotion_8020 --mode test --n_clips 197 --out "$D/predictions"
python - "$D" <<'PY'
from pathlib import Path
import sys,json
d=Path(sys.argv[1])/'predictions'
h=Path('/scratch/leuven/395/vsc39592/shared_yumin/cache_m2_hcaa')
ids=lambda p:[x['clip'] for x in json.load(open(p/'splits.json'))['test']]
assert ids(h)==ids(d) and len(set(ids(d)))==197
for c in ids(h):
 for suffix in ('_gt.npz','_s2c.npz'):assert (d/(c+suffix)).stat().st_size>0
print('197 paired clips verified in order')
PY
