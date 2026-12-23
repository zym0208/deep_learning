#!/bin/bash -l
# Unified evaluation of every model in the registry (CPU only, ~10-20 min for 7 systems).
#   sbatch eval.slurm                                   # all models + baselines
#   ONLY="My new model" sbatch eval.slurm               # just (re)score one entry, then rebuild tables
#   REG=/path/other_registry.json sbatch eval.slurm
#   FINAL=1 OUT=$VSC_SCRATCH/ueval/final sbatch --dependency=afterany:<jobs> eval.slurm   # everything, incl. sampling runs
# Needs: numpy, mido (pip --user), the private fingertip file tips.npz (prepare_tips.py; MANO-derived,
# never copy it to shared or public places).
#SBATCH -M wice
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH -t 02:00:00
#SBATCH -J ueval
#SBATCH -o ueval_%j.log
set -eo pipefail
HERE=${HERE:-$SLURM_SUBMIT_DIR}
REG=${REG:-$HERE/models_wice.json}
KIN=${KIN:-/scratch/leuven/394/vsc39484/playing_eval.99qYWb/tips.npz}
OUT=${OUT:-$VSC_SCRATCH/ueval/results}
module load cluster/wice/batch PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test -f "$KIN" || { echo "no tips.npz at $KIN (set KIN=...)"; exit 1; }
cd "$HERE"
# models added after submission: drop {"models": [...]} fragments into $REGD; FINAL=1 also adds the sampling runs
REGD=${REGD:-$VSC_SCRATCH/ueval/registry.d}
if [ -d "$REGD" ] || [ -n "$FINAL" ]; then
  MERGED=$OUT.registry.json
  mkdir -p "$(dirname "$OUT")"
  python merge_registry.py --base "$REG" --extra_dir "$REGD" \
    --extra_glob "$VSC_SCRATCH/wrist_exp/s2/entry_*.json" ${FINAL:+--speed_root $VSC_SCRATCH/speed} --out "$MERGED"
  REG=$MERGED
fi
if [ -n "$ONLY" ]; then
  python -u evaluate.py --registry "$REG" --kin "$KIN" --out "$OUT" --only "$ONLY"
else
  python -u evaluate.py --registry "$REG" --kin "$KIN" --out "$OUT" --baselines \
    --time_averaged "${TIMEAVG:-S2C pretrained,S2C fine-tuned (ft_real),Model 2,Model 2 + HCAA,Model 2 + Self (control)}"
fi
python report.py --results "$OUT" --registry "$REG"
python figures.py --results "$OUT" || echo "(figures failed: matplotlib?)"
python check_reproduction.py "$OUT/report/summary.csv" || echo "(see differences above)"
# small, MANO-free outputs for the report thread
tar czf "$OUT/../ueval_results_$(date +%m%d_%H%M).tgz" -C "$OUT" report models notes
ls -la "$OUT/.."
