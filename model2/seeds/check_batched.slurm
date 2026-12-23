#!/bin/bash -l
# Quick check of predict_batched.py on wICE with the December HCAA checkpoint (iteration 14000):
# 40 test clips, ~5 min. Compares with the December per-clip predictions (cache_m2_hcaa, which
# used the batch-1 mask in the denoiser) on the same 40 clips -> first estimate of the mask effect.
#   sbatch check_batched.slurm
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_h100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 00:30:00
#SBATCH -J m2chk
#SBATCH -o m2chk_%j.log
set -eo pipefail
REPO=${REPO:-$VSC_DATA/dl_hcaa}
SHARED=/scratch/leuven/395/vsc39592/shared_yumin
OUT=$VSC_SCRATCH/m2_seed_preds/check_cross_dec14000_batched
cd $VSC_SCRATCH/PianoMotion10M
module load cluster/wice/gpu_h100 PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
L=$VSC_SCRATCH/m2_logs/m2_hcaa
CK=$(ls $L | grep '^piano2pose-iter=14000-.*\.ckpt$')
time python $REPO/model2/run_variant.py --variant cross $REPO/model2/predict_batched.py \
  --exp_path $L --ckpt "$CK" --data_root /scratch/leuven/395/vsc39592/pianomotion_8020 --out $OUT --limit 40
REF=$VSC_SCRATCH/m2_seed_preds/check_ref40; mkdir -p $REF
python - $OUT $SHARED/cache_m2_hcaa $REF <<'PY'
import json, os, sys, numpy as np
out, dec, ref = sys.argv[1:]
items = json.load(open(out + '/splits.json'))['test']
for it in items:
    c = it['clip']
    a, b = np.load(f'{out}/{c}_gt.npz'), np.load(f'{dec}/{c}_gt.npz')
    assert all(np.allclose(a[k], b[k]) for k in ('right_pose', 'left_pose', 'right_trans', 'valid_right')), c
    pa, pb = np.load(f'{out}/{c}_s2c.npz'), np.load(f'{dec}/{c}_s2c.npz')
    assert np.allclose(pa['right_trans'], pb['right_trans'], atol=1e-5), ('stage 1 differs', c)
    for s in ('_gt.npz', '_s2c.npz'):
        if not os.path.exists(f'{ref}/{c}{s}'): os.symlink(f'{dec}/{c}{s}', f'{ref}/{c}{s}')
json.dump({'test': items}, open(ref + '/splits.json', 'w'))
print('GT identical and stage-1 wrist identical to December on', len(items), 'clips')
PY
python $REPO/model2/diag_hands.py --run cross_dec_masked 0 $REF --run cross_dec_nomask_batched 0 $OUT --out $OUT/diag_check.csv
python $REPO/model2/diag_summary.py $OUT/diag_check.csv --compare cross_dec_nomask_batched:cross_dec_masked --out $OUT/diag_check.md
