#!/bin/bash
# Step-7 change 7: the p48 regression report, ONE run alone (docs/m2/p48_regression.md). Usage: p48_regression.sh [OUT]
O=${1:-out/step7/p48_regression}
cd /home/arjun/polyzero-m2
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "REFUSED: dirty tree" >&2; exit 2; }
mkdir -p $O; LOG=$O/run.log
[ -e $LOG ] && { echo "REFUSED: $LOG exists (one run per directory)" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 OMP_NUM_THREADS=4
echo "start $(git rev-parse --short HEAD) $(date -Is)" > $LOG
for i in $(seq 1 90); do
  L=$(cut -d' ' -f1 /proc/loadavg)
  if awk "BEGIN{exit !($L < 1.0)}"; then echo "load $L ok $(date -Is)" >> $LOG; break; fi
  [ $i = 90 ] && { echo "VOID: load still $L after 30 min $(date -Is)" >> $LOG; exit 3; }
  sleep 20
done
timeout 3600 /home/arjun/polyzero/.venv/bin/python scripts/p48_regression.py --threads 4 --out $O/p48.jsonl >> $LOG 2>&1
echo "rc=$? load after $(cut -d' ' -f1 /proc/loadavg) done $(date -Is)" >> $LOG
