#!/bin/bash
# H1 gate step (2), CPU-4 slow-6 (checkpoint B). Untracked. Run: systemd-inhibit --what=sleep:idle --why="H1 slow6" bash out/h1_gate/s2.sh [names]
set -euo pipefail
R=/home/arjun/polyzero; cd $R; O=out/h1_gate; PY=$R/.venv/bin/python
IDLE="yes: Arjun 13 Dec ~20:31 'yes pc is free until tomorrow' (standing note for tonight's runs; advisor asked for a fresh note, see D44(12)); no other jobs"
[ "$(git rev-parse HEAD)" = "$(git rev-parse 'm1.8-gate-2^{commit}')" ] || { echo "HEAD off tag"; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo dirty; exit 1; }
OTHERS=$(ps -eo pid=,args= | grep -E '[.]venv/bin/python' | grep -v -E "^ *$$ " || true)
[ -z "$OTHERS" ] || { echo "other python jobs running: $OTHERS"; exit 1; }
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONPATH=$R
$PY -c "import torch,sys; sys.exit(torch.cuda.is_available())" || { echo "GPU visible"; exit 1; }
mkdir -p $O; (while :; do echo "$(date '+%F %T') $(cat /proc/loadavg)"; sleep 60; done) >> $O/uptime.log & trap "kill $!" EXIT
hdr() { $PY -c "import sys,types; sys.path.insert(0,'scripts'); import pregate as p; sys.stdout.write(p.make_header(types.SimpleNamespace(tag='m1.8-gate-2', idle=sys.argv[2]), int(sys.argv[1])))" "$1" "$IDLE"; }
# Step (2): CPU-4 slow-6 over the COUNTED rows (advisor change 6). Pass names explicitly if any row was re-timed (D43(6)).
SLOW="${*:-}"
if [ -z "$SLOW" ]; then
  SLOW=$($PY -c "import json;r={};[r.update({x['name']:x}) for x in map(json.loads,open('$O/cpu16_s0/results.jsonl'))];assert len(r)==32,len(r);print(*sorted(r,key=lambda n:-r[n]['seconds'])[:6])")
fi
H=$(hdr 4); echo "$H" | grep -q 'tag=m1.8-gate-2 dirty=False.*threads=4 cuda=False.*hashseed=0' || { echo "bad header: $H"; exit 1; }
printf '%s\n' "$H" >> $O/cpu4_slow6.log
echo "== h1 cpu4 slow6 start $(date -Is) names: $SLOW" >> $O/cpu4_slow6.log
rc=0; OMP_NUM_THREADS=4 $PY -m polyzero.bench.m1_gate --set h1 --names $SLOW --threads 4 --resume --out $O/cpu4_slow6 >> $O/cpu4_slow6.log 2>&1 || rc=$?
echo "== h1 cpu4 slow6 done rc=$rc $(date -Is)" >> $O/cpu4_slow6.log
