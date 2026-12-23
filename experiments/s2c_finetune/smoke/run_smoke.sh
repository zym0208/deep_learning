#!/bin/bash
# CPU smoke test of predict.py / finetune.py / finetune_posi.py on a tiny random S2C.
# Checks (printed as max |diff|): batched inference with mask 'on' == upstream batch-1 inference,
# and a clip's prediction does not depend on the batch it is in.  Needs torch, transformers<5, librosa, soundfile.
set -e
HERE=$(cd "$(dirname "$0")/.." && pwd); S2C=$(cd "$HERE/../../third_party/S2C" && pwd)
W=${1:-/tmp/s2c_smoke}; rm -rf $W; mkdir -p $W
python $HERE/smoke/make_fake_s2c.py $W $S2C
export S2C_DEVICE=cpu; cd $HERE
P="python predict.py --s2c_dir $S2C --pretrained_dir $W/pre/piano2pose --data_root $W/data --mode test --seeds 0"
$P --mask on --bs 2 --out $W/on_bs2 | grep SUMMARY
$P --mask on --bs 1 --out $W/on_bs1 | grep SUMMARY
$P --mask upstream --bs 1 --out $W/upstream_bs1 | grep SUMMARY
python - $W <<'PY'
import numpy as np, glob, sys
W = sys.argv[1]
for a, b in [('on_bs2', 'upstream_bs1'), ('on_bs2', 'on_bs1')]:
    d = max(np.abs(np.load(f)[k] - np.load(f.replace(a, b))[k]).max()
            for f in glob.glob(f'{W}/{a}/*_s2c.npz') for k in ('right_pose', 'left_pose', 'right_trans'))
    print(f'max |{a} - {b}| = {d:.2e}'); assert d < 1e-4
PY
python finetune.py --s2c_dir $S2C --pretrained_dir $W/pre/piano2pose --data_root $W/data --out $W/ft --iters 4 --bs 2 \
  --val_every 2 --sample_every 2 --workers 0 --legacy_val_batches 1 | grep -E "VAL|DONE"
python finetune_posi.py --s2c_dir $S2C --pretrained_dir $W/pre/piano2pose --data_root $W/data --out $W/posi --iters 4 --bs 2 \
  --val_every 2 --workers 0 --lr 1e-3 --warmup 1 | grep -E "DONE"
echo SMOKE OK
