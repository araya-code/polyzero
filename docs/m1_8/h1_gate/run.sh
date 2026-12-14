#!/bin/bash
# H1 gate step (1), CPU-16 (checkpoint B, advisor 14 Dec ~04:40: APPROVE WITH CHANGES). Untracked on purpose (HEAD stays on
# the tag). Run: systemd-inhibit --what=sleep:idle --why="H1 gate" bash out/h1_gate/run.sh   Step (2) CPU-4 slow-6 after
# D43(6) rows are resolved (s2.sh). Isolation: Claude reads only per-prop lines, the GATE line and name/tier/iou-level fields.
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
H=$(hdr 16); echo "$H" | grep -q 'tag=m1.8-gate-2 dirty=False.*threads=16 cuda=False.*blender=Blender 4.5.17.*hashseed=0' || { echo "bad header: $H"; exit 1; }
printf '%s\n' "$H" >> $O/cpu16_s0.log
echo "== h1 cpu16 start $(date -Is)" >> $O/cpu16_s0.log
rc=0; OMP_NUM_THREADS=16 $PY -m polyzero.bench.m1_gate --set h1 --export --resume --threads 16 --out $O/cpu16_s0 >> $O/cpu16_s0.log 2>&1 || rc=$?
echo "== h1 cpu16 done rc=$rc $(date -Is)" >> $O/cpu16_s0.log
