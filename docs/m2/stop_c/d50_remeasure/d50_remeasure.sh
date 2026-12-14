#!/bin/bash
# D50 re-measure (rule 2): ONE run, alone (load < 1 checked before each step), both models, frozen settings.
cd /home/arjun/polyzero-m2
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0
LOG=out/m2/d50_remeasure.log
quiet() { for i in $(seq 1 60); do L=$(cut -d' ' -f1 /proc/loadavg); if awk "BEGIN{exit !($L < 1.0)}"; then echo "load $L ok $(date -Is)" >> $LOG; return 0; fi; sleep 20; done; echo "load still $L, going on (recorded) $(date -Is)" >> $LOG; }
echo "start $(git rev-parse --short HEAD) $(date -Is)" > $LOG
for R in empirical uniform; do
  quiet
  OMP_NUM_THREADS=1 timeout 1800 /home/arjun/polyzero/.venv/bin/python scripts/leaf_sibling_build.py --rule $R \
    --out out/m2/d50_leaf_build_$R.json >> $LOG 2>&1
  echo "leaf build $R rc=$? $(date -Is)" >> $LOG
done
for P in 96 48; do
  quiet
  OMP_NUM_THREADS=4 timeout 3600 /home/arjun/polyzero/.venv/bin/python scripts/nano_spike_v1.py --threads 4 --no-batched \
    --leaf-batched --leaf-render-v2 --head-shared --leaf-build out/m2/d50_leaf_build_empirical.json \
    --presets nano5 nano10 nano15 --beam 8 --children 16 --batches 16 --parts $P --views 4 --grids 4 \
    --out out/m2/d50_spike_p$P.jsonl >> $LOG 2>&1
  echo "spike parts $P rc=$? $(date -Is)" >> $LOG
done
echo "done $(date -Is)" >> $LOG
