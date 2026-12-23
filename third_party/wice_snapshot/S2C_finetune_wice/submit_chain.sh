#!/bin/bash
# Run ONCE on the login node:  bash $VSC_DATA/S2C/submit_chain.sh
# Queues every remaining step so each starts by itself when the one before succeeds:
#   m2s_posi (62979835) -> m2s_diff -> cache_m2 -> eval Model2
#   cache_8020 (63007334) -> eval S2C_pretrained
set -e
id() { cut -d';' -f1; }

cd $VSC_DATA/PianoMotion10M
D=$(sbatch --parsable --dependency=afterok:62979835 m2s_diff.slurm | id)
echo "m2s_diff   $D  (after m2s_posi 62979835)"
C=$(sbatch --parsable --dependency=afterok:$D cache_m2.slurm | id)
echo "cache_m2   $C  (after m2s_diff $D)"

cd $VSC_DATA/S2C
E1=$(sbatch --parsable --dependency=afterok:63007334 eval_job.slurm cache_8020 S2C_pretrained | id)
echo "eval S2C   $E1 (after cache_8020 63007334)"
E2=$(sbatch --parsable --dependency=afterok:$C eval_job.slurm cache_m2 Model2 | id)
echo "eval M2    $E2 (after cache_m2 $C)"

echo
echo "Done. When everything has run: cat $VSC_DATA/S2C/results_table.md"
squeue -M wice -u $USER
