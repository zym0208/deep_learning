#!/bin/bash -l
# Sampling-speed study, quality part on CPU (no GPU queue): every few-step setting of grid_hcaa.txt
# (tasks 2,3) on all 197 test clips, batched, with stage 1 computed once. Then CPU seconds per clip
# at batch 1 (a laptop without a GPU) for the same settings and the 1000-step official sampler.
#   cd experiments/sampling_speed && sbatch speed_cpu.slurm
# The 1000-step reference is the finished $VSC_SCRATCH/m2_seed_preds/dec_cross_it14000_batched_nomask
# (same checkpoint, same no-mask setting); make_registry.py adds it. GPU seconds: speed_timing_gpu.slurm.
#SBATCH -M wice
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 36
#SBATCH -t 05:00:00
#SBATCH -J speed_cpu
#SBATCH -o speed_cpu_%j.log
set -eo pipefail
HERE=${HERE:-$SLURM_SUBMIT_DIR}
REPO=${REPO:-$(cd "$HERE/../.." && pwd)}
PM10M=${PM10M:-$VSC_SCRATCH/PianoMotion10M}
EXP=${EXP:-$VSC_SCRATCH/m2_logs/m2_hcaa}
DATA=${DATA:-/scratch/leuven/395/vsc39592/pianomotion_8020}
OUTROOT=${OUTROOT:-$VSC_SCRATCH/speed}
TASKS=${TASKS:-2,3}
VARIANT=${VARIANT:-cross}            # Self confirmation: VARIANT=self EXP=$VSC_SCRATCH/m2_logs/m2_selfattn ITER=8000
ITER=${ITER:-14000}                  #   PREFIX=self GRID=grid_confirm.txt TASKS=4 TIMING_TASKS=4
PREFIX=${PREFIX:-hcaa}
GRID=${GRID:-grid_hcaa.txt}
TIMING_TASKS=${TIMING_TASKS:-0,2}
module load cluster/wice/batch PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-36} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-36}
cd "$PM10M"
RUN="python -u $REPO/model2/run_variant.py --variant $VARIANT --no_singleton_mask $HERE/fast_batched.py
     --exp_path $EXP --ckpt piano2pose-iter=$ITER-*.ckpt --data_root $DATA --outroot $OUTROOT --device cpu
     --threads ${SLURM_CPUS_PER_TASK:-36} --grid $HERE/$GRID --prefix $PREFIX"
echo "=== quality, tasks $TASKS ($(date +%H:%M))"
$RUN --mode quality --tasks "$TASKS" --batch 40
echo "=== CPU timing ($(date +%H:%M))"
$RUN --mode timing --tasks "$TIMING_TASKS" --timing_clips 4 || echo "CPU timing failed (quality runs are kept)"
ls "$OUTROOT"; ls "$OUTROOT/timing" || true
