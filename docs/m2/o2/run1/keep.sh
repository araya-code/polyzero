#!/bin/bash
# D52 amendment O2 (2): the keep/reject timing run. Alone (load < 1 before each step), OMP 1, CPU only.
# Protocol fixed before it runs (o2_log section 2): 3 reps per arm, interleaved rust/scalar; unit per model =
# arm_ms_per_child + arm_mask_ms_per_child; median of the 3 reps per arm per model; ratio = control / Rust.
cd /home/arjun/polyzero-m2
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 OMP_NUM_THREADS=1
LOG=out/o2/keep.log
PY=/home/arjun/polyzero/.venv/bin/python
quiet() { for i in $(seq 1 90); do L=$(cut -d' ' -f1 /proc/loadavg); if awk "BEGIN{exit !($L < 1.0)}"; then echo "load $L ok $(date -Is)" >> $LOG; return 0; fi; sleep 20; done; echo "load still $L, going on (recorded) $(date -Is)" >> $LOG; }
echo "start $(git rev-parse --short HEAD) dirty $(git status --porcelain | wc -l) $(date -Is)" > $LOG
for rep in 1 2 3; do
  for arm in rust scalar; do
    quiet
    timeout 1800 $PY scripts/leaf_sibling_build.py --rule empirical --mask --native $arm --out out/o2/keep_${arm}_$rep.json >> $LOG 2>&1
    echo "$arm rep $rep rc=$? $(date -Is)" >> $LOG
  done
done
echo "done $(date -Is)" >> $LOG
