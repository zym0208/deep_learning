#!/bin/bash
# Juha's plan: frozen HuBERT + saved features + decoder comparison. Run ONCE on the login node,
# AFTER patch_pm10m.py has printed "patched ...":   bash $VSC_DATA/PianoMotion10M/chain2.sh
set -e
id() { cut -d';' -f1; }
cd $VSC_DATA/PianoMotion10M

# old Model 2 chain (fine-tuned HuBERT) is replaced; S2C jobs (ft_real, cache_8020, eval S2C) stay
scancel -M wice 62979835 63009786 63009787 63009789 2>/dev/null || true

X=$(sbatch --parsable m2f_extract.slurm | id)
P4=$(sbatch --parsable --dependency=afterok:$X m2f_posi.slurm m2f_posi_tf4 transformer 4 | id)
P2=$(sbatch --parsable --dependency=afterok:$X m2f_posi.slurm m2f_posi_tf2 transformer 2 | id)
G=$(sbatch --parsable --dependency=afterok:$X m2f_posi.slurm m2f_posi_gru gru 2 | id)
M=$(sbatch --parsable --dependency=afterok:$X m2f_posi.slurm m2f_posi_mlp mlp 1 | id)
EP=$(sbatch --parsable --dependency=afterany:$P4:$P2:$G:$M m2f_eval_posi.slurm | id)
D=$(sbatch --parsable --dependency=afterok:$P4 m2f_diff.slurm | id)
C=$(sbatch --parsable --dependency=afterok:$D cache_m2.slurm | id)
cd $VSC_DATA/S2C
E=$(sbatch --parsable --dependency=afterok:$C eval_job.slurm cache_m2 Model2 | id)

cat <<TXT
features + smoke tests   $X
stage 1 transformer 4    $P4   (main, guides stage 2)
stage 1 transformer 2    $P2
stage 1 GRU              $G
stage 1 MLP              $M
decoder table            $EP   -> \$VSC_DATA/S2C/decoder_table.md
stage 2 diffusion        $D
Model 2 predictions      $C
Model 2 evaluation       $E    -> \$VSC_DATA/S2C/results_table.md
TXT
squeue -M wice -u $USER
