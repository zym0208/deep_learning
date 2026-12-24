#!/bin/bash
# Submit the S2C fine-tuning experiments on wICE.   Usage:  bash jobs/submit.sh <group> [...]
#   audit   split audit (login node, seconds)
#   A       released model + December ft_real on the 197 test clips, 3 seeds, mask on/off  (2 GPU jobs)
#   B       fine-tune the wrist (position) predictor; then its test predictions (chained)
#   C       U-Net fine-tuning runs C1..C5 with full validation (5 GPU jobs)
#   C1..C5  one of them
#   TEST    test predictions for the run chosen on VALIDATION; DEPS=<C job ids joined by :> queues it after them
#   REPORT  comparison tables from whatever predictions exist (login node, CPU)
# Env overrides: PART (default gpu_h100), OUT (default $VSC_SCRATCH/s2c_ft2), S2C, PRE, DATA.
# On gpu_a100_debug (1 h limit) fine-tuning runs save resume.pt after 50 min and requeue themselves.
set -e
FT_DIR=$(cd "$(dirname "$0")/.." && pwd); export FT_DIR
S2C=${S2C:-$VSC_SCRATCH/s2c_ft}                       # S2C code with apply_s2c_fixes + checkpoints/
PRE=${PRE:-$S2C/checkpoints/s2c/piano2pose}            # released model
FTREAL=${FTREAL:-$VSC_SCRATCH/s2c_ft/ft_real_best}     # December fine-tune (iter 1000)
DATA=${DATA:-/scratch/leuven/395/vsc39592/pianomotion_8020}
SH=/scratch/leuven/395/vsc39592/shared_yumin
CLIPS=$SH/cache_m2_hcaa/splits.json                    # the 197 test clips used by every table
OUT=${OUT:-$VSC_SCRATCH/s2c_ft2}; mkdir -p $OUT/logs $OUT/preds $OUT/runs
PART=${PART:-gpu_h100}
export LOGDIR=$OUT/logs OUT
COMMON="--s2c_dir $S2C --data_root $DATA"
PRED="python predict.py $COMMON --mode test --clips_json $CLIPS --check_trans_against $SH/cache_8020 --seeds 0 1 2 --bs 66"

sub() {   # sub <name> <wall> <cmd> [run_dir] [dependency]
  local dep=""; [ -n "$5" ] && dep="--dependency=afterok:$5"
  local wall=$2 tlim=""
  if [[ $PART == *debug* ]]; then wall=01:00:00; fi
  WALL=$wall RUN=$4 CMD="$3" sbatch --parsable -M wice -p $PART -t $wall -J $1 -o $OUT/logs/%x_%j.log $dep --export=ALL "$FT_DIR/jobs/job.slurm" | cut -d';' -f1
}
TL="--time_limit_min 135"; [[ $PART == *debug* ]] && TL="--time_limit_min 48"
FT="python finetune.py $COMMON --pretrained_dir $PRE --iters 3000 --val_every 250 --sample_every 500 $TL"

for g in "$@"; do case $g in
audit)
  python3 "$FT_DIR/audit_split.py" --ours $DATA --official /scratch/leuven/395/vsc39592/pianomotion \
      --pretrained $S2C/checkpoints/s2c --out $OUT/audit_split.json ;;
A)  # A1 starts with a 4-clip diagnostic against the December cache (diag_check.py)
  DIAG="python diag_check.py --s2c_dir $S2C --pretrained_dir $PRE --data_root $DATA --clips_json $CLIPS --cache $SH/cache_8020 --cache2 $SH/cache_ft_real --n 4"
  sub s2cA1 01:30:00 "$DIAG; $PRED --pretrained_dir $PRE --mask on  --out $OUT/preds/pre_on  && $PRED --pretrained_dir $PRE --mask off --out $OUT/preds/pre_off"
  sub s2cA2 01:30:00 "$PRED --pretrained_dir $FTREAL --mask on --out $OUT/preds/ftreal_on && $PRED --pretrained_dir $PRE --mask on --posi_mask off --out $OUT/preds/pre_posioff" ;;
B)
  R=$OUT/runs/posi_head
  J=$(sub s2cB1 01:30:00 "python finetune_posi.py $COMMON --pretrained_dir $PRE --out $R --iters 3000 --bs 16 --lr 2e-5 --val_every 100")
  echo "B1 $J"
  sub s2cB2 01:30:00 "M=\$(python -c \"import torch;print(torch.load('$R/posi_ft.pt',map_location='cpu',weights_only=False)['mask'])\") && $PRED --pretrained_dir $PRE --posi_dir $R --mask on --posi_mask \$M --out $OUT/preds/pre_posift" "" $J ;;
C1) # December recipe, now with full validation + the December validation repeated twice
  sub s2cC1 02:30:00 "$FT --out $OUT/runs/C1_dec --bs 2 --lr 1e-5 --sched const --warmup 0 --clip_grad 0 --ema 0 --legacy_val_batches 4 --legacy_val_repeats 2" $OUT/runs/C1_dec ;;
C2) # batch 16 (as pretraining), pretraining LR 5e-6, warm-up + cosine, EMA, grad clip
  sub s2cC2 02:30:00 "$FT --out $OUT/runs/C2_bs16 --bs 16 --lr 5e-6 --ema 0.999" $OUT/runs/C2_bs16 ;;
C3) # C2 + decoupled L2-SP pull toward the released weights
  sub s2cC3 02:30:00 "$FT --out $OUT/runs/C3_sp --bs 16 --lr 5e-6 --ema 0.999 --sp_decay 50" $OUT/runs/C3_sp ;;
C4) # only the audio-condition encoder (75M of 768M parameters)
  sub s2cC4 02:30:00 "$FT --out $OUT/runs/C4_cond --bs 16 --lr 1e-5 --ema 0.999 --scope cond" $OUT/runs/C4_cond ;;
C5) # C2 with the position predictor in eval mode while computing conditions
  sub s2cC5 02:30:00 "$FT --out $OUT/runs/C5_posieval --bs 16 --lr 5e-6 --ema 0.999 --posi_eval 1" $OUT/runs/C5_posieval ;;
C2S) # single short run if GPU time is scarce: C2 recipe, 1,500 steps (cosine over 1,500), full validation every 250,
     # sampling validation + the December validation (2 repeats) at steps 0/500/1000/1500 -> answers H2 and H3 in one run
  sub s2cC2S 01:30:00 "python finetune.py $COMMON --pretrained_dir $PRE --iters 1500 --val_every 250 --sample_every 500 $TL --out $OUT/runs/C2S_bs16 --bs 16 --lr 5e-6 --ema 0.999 --legacy_val_batches 4 --legacy_val_repeats 2" $OUT/runs/C2S_bs16 ;;
C) for c in C1 C2 C3 C4 C5; do bash "$0" $c; done ;;
TEST) # runs after the C jobs (DEPS="id:id:..."; afterany so one failed run does not block it).
  # Chooses the run on VALIDATION inside the job, predicts the 197 test clips (3 seeds), also with
  # the fine-tuned wrist predictor when B produced one, then writes the comparison tables.
  D=""; [ -n "$DEPS" ] && D="--dependency=afterany:$DEPS"
  R=$OUT/runs/posi_head
  # guard: if a fine-tuning run is still going (resume.pt, no DONE), requeue TEST in 30 min instead
  # guard: if a fine-tuning run is still going (resume.pt, no DONE), requeue TEST in 30 min instead;
  # at most 8 waits (4 h), then test whatever has finished
  GUARD="W=\$(cat $OUT/test_waits 2>/dev/null || echo 0); for r in $OUT/runs/C*/; do if [ -f \$r/resume.pt ] && [ ! -f \$r/DONE ] && [ \$W -lt 8 ]; then echo \$((W+1)) > $OUT/test_waits; echo waiting for \$r, wait \$((W+1)) of 8; sbatch -M wice -p $PART -t 02:00:00 -J s2cTEST -o $OUT/logs/%x_%j.log --begin=now+30minutes --export=ALL $FT_DIR/jobs/job.slurm; exit 0; fi; done"
  CMD="$GUARD; python select_best.py $OUT/runs | tee $OUT/selection.md && SEL=\$(python select_best.py $OUT/runs --print_ckpt) && echo selected \$SEL && $PRED --pretrained_dir $PRE --unet_ckpt \$SEL --mask on --out $OUT/preds/ft_best"
  CMD="$CMD && if [ -f $R/posi_ft.pt ]; then M=\$(python -c \"import torch;print(torch.load('$R/posi_ft.pt',map_location='cpu',weights_only=False)['mask'])\"); $PRED --pretrained_dir $PRE --unet_ckpt \$SEL --posi_dir $R --mask on --posi_mask \$M --out $OUT/preds/ft_best_posift; fi"
  CMD="$CMD; bash $FT_DIR/jobs/report.sh"
  WALL=02:00:00 RUN= CMD="$CMD" sbatch --parsable -M wice -p $PART -t 02:00:00 -J s2cTEST -o $OUT/logs/%x_%j.log $D --export=ALL "$FT_DIR/jobs/job.slurm" ;;
REPORT) bash "$FT_DIR/jobs/report.sh" ;;
*) echo "unknown group $g"; exit 1 ;;
esac; done
