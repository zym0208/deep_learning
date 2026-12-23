# Paths on wICE for the wrist experiments. Source from experiments/wrist/jobs.
export DATA=/scratch/leuven/395/vsc39592/pianomotion_8020
export FEAT=/scratch/leuven/395/vsc39592/pm_feats_hubert_base
export S=/scratch/leuven/395/vsc39592/shared_yumin
export OUT=${OUT:-$VSC_SCRATCH/wrist_exp}
# the checkpoint train_diffusion.py loads for stage 2: sorted(name)[-1] in the folder
export POSI_CKPT=$S/m2f_posi_tf4/$(ls $S/m2f_posi_tf4 | grep '\.ckpt' | sort | tail -1)
export POSI7000=$(ls $S/m2f_posi_tf4/piano2posi-iter=7000-*.ckpt 2>/dev/null | head -1)
export PM10M=${PM10M:-$VSC_SCRATCH/PianoMotion10M}
module load cluster/wice/gpu_h100 2>/dev/null
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
export PYTHONPATH=$HOME/.local/lib/python3.13/site-packages:$PYTHONPATH
