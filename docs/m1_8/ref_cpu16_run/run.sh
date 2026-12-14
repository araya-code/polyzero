#!/bin/bash
# D44 reference: native Linux CPU-16, GPU hidden, clocks lifted; the 45 s0 then the 7 s0-2. Resumable.
cd /home/arjun/polyzero
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=16 PYTHONUNBUFFERED=1
( while true; do echo "$(date -Is) $(cat /proc/loadavg)"; sleep 60; done ) >> out/linux16_ref/uptime.log &
UP=$!
systemd-inhibit --what=sleep:idle --who=polyzero --why="D44 reference run" bash -c '
.venv/bin/python scripts/lifted_build.py --out out/linux16_ref/m1v2 --set m1v2 --seeds 0 --threads 16 >> out/linux16_ref/m1v2.log 2>&1 &&
.venv/bin/python scripts/lifted_build.py --out out/linux16_ref/examples --set examples --seeds 0 1 2 --threads 16 >> out/linux16_ref/examples.log 2>&1'
echo "ALLDONE rc=$? $(date -Is)" >> out/linux16_ref/status.txt
kill $UP
