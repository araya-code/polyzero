#!/bin/bash
# D48(2) proof chain: wait for the rescore (d) -> glb byte identity (e) -> 3 refines byte identity vs ref_cpu16 (d2).
set -uo pipefail
cd /home/arjun/polyzero-m2
P=$(cat out/m2/d48_rescore.pid); while kill -0 $P 2>/dev/null; do sleep 15; done
out/m2/d48_glb.sh
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 PYTHONPATH=/home/arjun/polyzero-m2 OMP_NUM_THREADS=16
PY=/home/arjun/polyzero/.venv/bin/python; O=out/m2/d48_refines; rm -rf $O; mkdir -p $O
$PY scripts/lifted_build.py 20_tank --set m1v2 --seeds 0 --threads 16 --out $O/m1v2 > $O/m1v2.log 2>&1; echo "lifted m1v2 rc=$?" > $O/summary.txt
$PY scripts/lifted_build.py well watchtower --set examples --seeds 0 --threads 16 --out $O/examples > $O/examples.log 2>&1; echo "lifted examples rc=$?" >> $O/summary.txt
for f in $(find $O -name '*.yaml' -path '*progs*'); do
  b=$(basename $f); r=docs/m1_8/ref_cpu16/progs/$b
  if [ -f $r ]; then cmp -s $f $r && echo "(d2) $b identical" || echo "(d2) $b DIFFERS"; else echo "(d2) $b no ref"; fi
done >> $O/summary.txt
echo "== chain done $(date -Is)" >> $O/summary.txt
