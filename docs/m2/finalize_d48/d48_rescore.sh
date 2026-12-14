#!/bin/bash
# D48(2) proof (d): --rescore of the M1.8 gate-45 rows and the H1 gate rows on the new kernel: 0 field differences.
set -uo pipefail
R=/home/arjun/polyzero-m2; cd $R; O=out/m2/d48_rescore; PY=/home/arjun/polyzero/.venv/bin/python; mkdir -p $O
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONPATH=$R
echo "== start $(date -Is) HEAD $(git rev-parse --short HEAD) dirty=$(git status --porcelain -- polyzero | wc -l)" > $O/summary.txt
for s in h1:docs/m1_8/h1_gate/cpu16_s0 m1v2:/home/arjun/polyzero/docs/m1_8/pregate2/gate_s0; do
  set_=${s%%:*}; src=${s#*:}; d=$O/rescore_$set_
  rm -rf $d; mkdir -p $d; cp -r $src/progs $d/; cp $src/results.jsonl $d/results.jsonl
  OMP_NUM_THREADS=8 $PY -m polyzero.bench.m1_gate --set $set_ --rescore --threads 8 --out $d > $d.log 2>&1; echo "rescore $set_ rc=$?" >> $O/summary.txt
  $PY scripts/rescore_cmp.py $src/results.jsonl $d/results.jsonl "(d) rescore $set_" >> $O/summary.txt 2>&1
done
echo "== done $(date -Is)" >> $O/summary.txt
