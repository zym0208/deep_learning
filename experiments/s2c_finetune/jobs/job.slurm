#!/bin/bash -l
#SBATCH -M wice
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH -o %x_%j.log
# Generic runner used by submit.sh.  Env: CMD (python command run from experiments/s2c_finetune),
# RUN (output folder; if it holds resume.pt after CMD exits 0, the same job is queued again).
set -o pipefail
cd "$FT_DIR"
module load cluster/wice/${SLURM_JOB_PARTITION%%_debug} 2>/dev/null
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
export OMP_NUM_THREADS=4
export USE_HUB_KERNELS=NO   # transformers 5.x: no runtime kernel download from the Hub (HTTP 429 killed B1)
echo "== $SLURM_JOB_NAME job $SLURM_JOB_ID on $SLURM_JOB_PARTITION $(hostname) $(date)"
echo "== git $(git rev-parse --short HEAD)"
echo "== CMD: $CMD"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
eval "$CMD"
RC=$?
echo "== exit $RC $(date)"
if [ $RC -eq 0 ] && [ -n "$RUN" ] && [ -f "$RUN/resume.pt" ]; then
  N=$(( $(cat "$RUN/pieces" 2>/dev/null || echo 1) + 1 )); echo $N > "$RUN/pieces"
  if [ $N -le ${MAXPIECES:-8} ]; then
    echo "== resubmitting piece $N"
    sbatch -M wice -p "$SLURM_JOB_PARTITION" -t "$WALL" -J "$SLURM_JOB_NAME" -o "$LOGDIR/%x_%j.log" --export=ALL jobs/job.slurm
  fi
fi
exit $RC
