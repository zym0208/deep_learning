#!/bin/bash -l
#SBATCH -A lp_deeplearning_gt_2026b
#SBATCH -M wice
#SBATCH -p gpu_a100_debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH -t 01:00:00
#SBATCH -J ft_real
#SBATCH -o ft_real_%j.log
# S2C fine-tune (ft_real) in 1-hour debug pieces. Each piece trains ~40 min, writes
# logs/ft_real/resume.pt and queues the next piece, until logs/ft_real/DONE exists.
# Start (or restart) with:  cd $VSC_SCRATCH/s2c_ft && sbatch ft_real_piece.slurm
EXP=${EXP:-ft_real}
MAXPIECES=${MAXPIECES:-20}
cd $VSC_SCRATCH/s2c_ft
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
python -c "import transformers, einops, cv2, imageio, librosa, mido, scipy, tqdm" 2>/dev/null || \
  python -m pip install --user -q transformers einops opencv-python-headless imageio librosa mido scipy tqdm
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
OUT=logs/$EXP; mkdir -p $OUT
[ -f $OUT/max_pieces ] && MAXPIECES=$(cat $OUT/max_pieces)   # cap file wins over env
N=$(( $(cat $OUT/pieces 2>/dev/null || echo 0) + 1 )); echo $N > $OUT/pieces
echo "== piece $N of $EXP, job $SLURM_JOB_ID, $(date)"
CONT=""; [ -f $OUT/resume.pt ] && CONT=--continue_train
python train_diffusion.py --experiment_name $EXP \
  --pretrained_dir checkpoints/s2c/piano2pose --piano2posi_path checkpoints/s2c/piano2posi \
  --data_root /scratch/leuven/395/vsc39592/pianomotion_8020 \
  --is_random --adjust --xyz_guide --unet_dim 256 --bs_dim 96 --train_sec 8 \
  --encoder_type transformer --num_layer 4 --fusion 4 --obj pred_v \
  --batch_size 2 --valid_batch_size 2 --lr 1e-5 --iterations 3000 \
  --check_val_every_n_iteration 500 --save_every_n_iteration 500 \
  --max_val_batches 4 --time_limit_min ${TLIM:-40} \
  --train_vel_w ${VELW:-0} --train_acc_w ${ACCW:-0} $CONT
RC=$?
echo "== python exit $RC, $(date)"; ls -la $OUT | grep -E "ckpt|resume|DONE"
if [ $RC -eq 0 ] && [ ! -f $OUT/DONE ] && [ -f $OUT/resume.pt ] && [ $N -lt $MAXPIECES ]; then
  sbatch --export=ALL,EXP=$EXP,VELW=${VELW:-0},ACCW=${ACCW:-0},MAXPIECES=$MAXPIECES ft_real_piece.slurm
fi
