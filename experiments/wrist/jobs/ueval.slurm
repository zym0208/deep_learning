#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -J wrist_ueval
#SBATCH -o wrist_ueval_%j.log
# Shared evaluation (experiments/unified_eval, copied to $UEVAL_CODE) of the stage 2 runs built
# on the new stage 1, next to the original Model 2, into $OUT/ueval (separate from the shared results).
#   UEVAL_CODE=$OUT/unified_eval sbatch --dependency=afterany:<s2 A>:<s2 B> ueval.slurm
set -eo pipefail
cd $SLURM_SUBMIT_DIR; source env.sh
: ${UEVAL_CODE:?folder with the unified_eval code}
KIN=${KIN:-/scratch/leuven/394/vsc39484/playing_eval.99qYWb/tips.npz}
R=$OUT/ueval; mkdir -p $R
python - $UEVAL_CODE/models_wice.json $R/registry.json $OUT/s2/entry_*.json <<'PY'
import json, sys
reg = json.load(open(sys.argv[1]))
names = []
for f in sys.argv[3:]:
    e = json.load(open(f)); reg["models"].append(e); names.append(e["name"])
json.dump(reg, open(sys.argv[2], "w"), indent=1)
open(sys.argv[2] + ".only", "w").write(",".join(["Model 2", "Model 2 + HCAA"] + names))
print("added", names)
PY
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $UEVAL_CODE
python -u evaluate.py --registry $R/registry.json --kin $KIN --out $R/results --only "$(cat $R/registry.json.only)" --baselines \
  --time_averaged "$(cat $R/registry.json.only)"
python report.py --results $R/results --registry $R/registry.json
python figures.py --results $R/results || echo "(figures failed)"
tar czf $OUT/wrist_ueval_$(date +%m%d_%H%M).tgz -C $R/results report models
ls -la $OUT
