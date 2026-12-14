#!/bin/bash
# Post-checkpoint-C report-only check (D43 amendment 1(i), D44(12)): the 45 at s0 on the native Linux GPU path vs the
# CPU-16 reference (docs/m1_8/ref_cpu16). Never a gate reference. Code = tag m1.8-gate-2 (HEAD a01310c is docs only).
set -euo pipefail
R=/home/arjun/polyzero; cd $R; O=out/post_c; PY=$R/.venv/bin/python
[ -z "$(git diff --stat m1.8-gate-2 -- polyzero targets examples scripts tests)" ] || { echo "code differs from tag"; exit 1; }
OTHERS=$(ps -eo pid=,args= | grep -E '[.]venv/bin/python' || true); [ -z "$OTHERS" ] || { echo "busy: $OTHERS"; exit 1; }
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONPATH=$R OMP_NUM_THREADS=16
$PY -c "import torch,sys; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'); sys.exit(not torch.cuda.is_available())"
(while :; do echo "$(date '+%F %T') $(cat /proc/loadavg)"; sleep 60; done) >> $O/uptime.log & trap "kill $!" EXIT
echo "== post-C gpu45 start $(date -Is) $(git rev-parse --short HEAD)" >> $O/gpu_s0.log
rc=0; $PY -m polyzero.bench.m1_gate --set m1v2 --threads 16 --resume --out $O/gpu_s0 >> $O/gpu_s0.log 2>&1 || rc=$?
echo "== post-C gpu45 done rc=$rc $(date -Is)" >> $O/gpu_s0.log
