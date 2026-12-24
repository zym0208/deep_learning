#!/bin/bash
# Comparison tables from the predictions in $OUT/preds (CPU, seconds). Writes $OUT/report/*.md|json
OUT=${OUT:-$VSC_SCRATCH/s2c_ft2}; FT_DIR=${FT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
mkdir -p $OUT/report; cd $OUT/preds
have() { for d in "$@"; do [ -d "$d" ] && printf '%s=%s ' "$d" "$OUT/preds/$d"; done; }
python3 $FT_DIR/compare.py --ref pre_on=$OUT/preds/pre_on --sys $(have pre_off pre_posioff ftreal_on pre_posift ft_best ft_best_posift) --out $OUT/report/test_vs_released.md
[ -d ftreal_on ] && python3 $FT_DIR/compare.py --ref ftreal_on=$OUT/preds/ftreal_on --sys $(have ft_best ft_best_posift) --out $OUT/report/test_vs_december.md
python3 $FT_DIR/select_best.py $OUT/runs > $OUT/report/validation_runs.md 2>/dev/null
cp $OUT/runs/*/val_log.csv $OUT/report/ 2>/dev/null; for r in $OUT/runs/*/; do n=$(basename $r); [ -f $r/val_log.csv ] && cp $r/val_log.csv $OUT/report/val_log_$n.csv; done
ls -la $OUT/report
# upstream batch-coupled audio normalisation (old outputs kept as jointnorm_*) vs per-clip normalisation
J=$(for d in pre_off ftreal_on pre_posioff; do [ -d $OUT/preds/jointnorm_$d ] && printf 'jointnorm_%s=%s ' $d $OUT/preds/jointnorm_$d; done)
[ -d $OUT/preds/jointnorm_pre_on ] && python3 $FT_DIR/compare.py --ref pre_on=$OUT/preds/pre_on --sys jointnorm_pre_on=$OUT/preds/jointnorm_pre_on $J --out $OUT/report/test_audio_norm.md
[ -d $OUT/preds/jointnorm_pre_on ] && python3 $FT_DIR/compare.py --ref jointnorm_pre_on=$OUT/preds/jointnorm_pre_on --sys $(for d in pre_off ftreal_on pre_posioff; do [ -d $OUT/preds/jointnorm_$d ] && printf 'jointnorm_%s=%s ' $d $OUT/preds/jointnorm_$d; done) --out $OUT/report/test_jointnorm_internal.md
python3 $FT_DIR/plot_curves.py --runs $OUT/runs --out $OUT/report/figs 2>/dev/null
cat $OUT/report/*.md
