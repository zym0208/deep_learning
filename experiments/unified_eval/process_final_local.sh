#!/bin/bash
# usage: process_final.sh <tgz> ; builds /tmp/fin (cluster) and /tmp/fin_t (A100 timing applied), writes /tmp/fin_out
set -e
TGZ=$1; UE=/home/user/deep_learning/experiments/unified_eval
rm -rf /tmp/fin /tmp/fin_t /tmp/fin_out; mkdir -p /tmp/fin /tmp/fin_out
tar xzf "$TGZ" -C /tmp/fin
cp -r /tmp/fin /tmp/fin_t
python3 $UE/apply_timing.py --results /tmp/fin_t --timing /mnt/project-files/gpu_timing_a100.csv > /tmp/fin_out/apply_timing.log
python3 $UE/report.py --results /tmp/fin_t > /dev/null 2>&1
python3 - <<'PY'
import csv
a=open('/tmp/fin/report/tables.md').read(); b=open('/tmp/fin_t/report/tables.md').read()
k='## Sampling steps'
assert a.count(k)==1 and b.count(k)==1
open('/tmp/fin_out/tables.md','w').write(a[:a.index(k)]+b[b.index(k):])
def rd(p):
    with open(p) as f: r=csv.DictReader(f); return r.fieldnames, list(r)
fa,ra=rd('/tmp/fin/report/summary.csv'); fb,rb=rd('/tmp/fin_t/report/summary.csv')
rows=[r for r in ra if r['metric']!='sec_per_clip']+[r for r in rb if r['metric']=='sec_per_clip']
with open('/tmp/fin_out/summary.csv','w',newline='') as f:
    w=csv.DictWriter(f,fa,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
PY
cp /tmp/fin/report/{runs.csv,keys_curves.csv,paired.csv} /tmp/fin_out/
python3 $UE/figures.py --results /tmp/fin --out /tmp/fin_out > /dev/null 2>&1
ls /tmp/fin_out
