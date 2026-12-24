#!/bin/bash -l
# One stage-2 training run of a Model 2 variant with a fixed seed.
#   sbatch --export=ALL,VARIANT=gated,SEED=1 train_run.slurm      (or use submit_seeds.sh)
# Identical to the December m2_hcaa / m2_selfattn command (Parnia's m2f_diff settings, gpu_h100),
# except: --seed, and the run also keeps last_state.pt / final_state.pt (see run_variant.py).
# Stage 1 is FIXED to m2f_posi_tf4 for every run, so all variants see the same wrist guide.
# If the job hits the time limit, submit it again with the same VARIANT/SEED: it resumes.
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_h100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 03:00:00
#SBATCH -J m2train
#SBATCH -o m2train_%x_%j.log

: "${VARIANT:?set VARIANT=baseline|self|cross|gated|s2cdiff}" "${SEED:?set SEED}"
PM10M=${PM10M:-$VSC_SCRATCH/PianoMotion10M}
LOGDIR=${LOGDIR:-$VSC_SCRATCH/m2_logs/seeds}
REPO=${REPO:-$VSC_DATA/deep_learning_git}
POSI=${POSI:-/scratch/leuven/395/vsc39592/shared_yumin/m2f_posi_tf4}
FEAT=${FEAT:-/scratch/leuven/395/vsc39592/pm_feats_hubert_base}
DATA=${DATA:-/scratch/leuven/395/vsc39592/pianomotion_8020}
NAME=${VARIANT}_s${SEED}

set -eo pipefail
cd "$PM10M"
module load cluster/wice/${GPUMOD:-gpu_h100} PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
mkdir -p "$LOGDIR"
if [ -f "$LOGDIR/$NAME/final_state.pt" ]; then echo "$NAME already finished"; exit 0; fi
RESUME=""; ls "$LOGDIR/$NAME"/*.ckpt >/dev/null 2>&1 && RESUME="--continue_train"
echo "run $NAME  variant=$VARIANT seed=$SEED  repo=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)  $RESUME"

python "$REPO/model2/run_variant.py" --variant "$VARIANT" --seed "$SEED" train_diffusion.py \
  --experiment_name "$NAME" --logdir "$LOGDIR" $RESUME \
  --data_root "$DATA" \
  --feat_root "$FEAT" --freeze_audio \
  --piano2posi_path "$POSI" \
  --is_random --adjust --train_sec 8 --bs_dim 96 --xyz_guide --unet_dim 256 --encoder_type transformer --num_layer 4 \
  --batch_size 8 --valid_batch_size 4 --lr 5e-5 \
  --iterations 20000 --check_val_every_n_iteration 1000 --save_every_n_iteration 1000

test -f "$LOGDIR/$NAME/final_state.pt"
