#!/bin/bash
# D52 STOP C re-measure (pre-registered: D52 + advisor_d52_review item 7 + D52 amendment O2 (6) + advisor 15 Dec Q4).
# ONE run, alone (load < 1 before each step). Usage: stopc2.sh ARM CODE_COMMIT [OUT_DIR]
#   ARM = rust | scalar | python (the arm fixed by D52 amendment (O2 control arm): rust only if keep run 2 passed)
#   CODE_COMMIT = the commit named in DECISIONS for this run; HEAD may only add docs/ on top of it.
# Chosen row: decoder's real mask (rule (b) empirical + mask), ARM's build + mask, Rust raster keys (kept, o2_log 3a).
# Alongside: the Python masked path (numpy + torch raster), unmasked (b) and uniform leaf builds; the verdict
# (scripts/stopc2_verdict.py) adds the derived numpy + Rust-raster row.
# Guards (Q4 item 3): clean tree, HEAD = CODE_COMMIT + docs only, CODE_COMMIT named in docs/DECISIONS.md, the Rust lib
# sha256 + src hash = keep run 1's provenance, scalar_arm.py sha256 = the control-arm row's. Any failure: no run.
# quiet() (item 4): load not < 1 within 30 min -> the run is VOID (its numbers are never read; relaunch once).
ARM=${1:?arm}
CODE=${2:?code commit}
O=${3:-out/stopc2}
case "$ARM" in rust|scalar|python) ;; *) echo "ARM must be rust, scalar or python" >&2; exit 2;; esac
cd /home/arjun/polyzero-m2
LIB_SHA=902b0b8485412af6ccbccace13b9a9694804d1b3231784a7ff9cf38463dfb0c7   # keep run 1 provenance (9000a42)
SRC_HASH=16823846420504684972
SCALAR_SHA=87a42a8e0d1e7776da059fc2a8f5459404ff1b817b4915596e4ae7b1dc254d71  # D52 amendment (O2 control arm), 466f98a
fail() { echo "REFUSED: $*" >&2; exit 2; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || fail "dirty tree"
git merge-base --is-ancestor "$CODE" HEAD || fail "$CODE is not an ancestor of HEAD"
[ -z "$(git diff --name-only "$CODE" HEAD -- . ':!docs')" ] || fail "HEAD changes more than docs/ since $CODE"
grep -q "$(git rev-parse --short=7 "$CODE")" docs/DECISIONS.md || fail "$CODE is not named in docs/DECISIONS.md"
[ "$(sha256sum native/target/release/libpz_native.so | cut -d' ' -f1)" = "$LIB_SHA" ] || fail "native lib sha256"
PY=/home/arjun/polyzero/.venv/bin/python
[ "$(PYTHONPATH=. $PY -c 'from polyzero import native; print(native.source_hash())')" = "$SRC_HASH" ] || fail "src hash"
[ "$(sha256sum polyzero/kernel/scalar_arm.py | cut -d' ' -f1)" = "$SCALAR_SHA" ] || fail "scalar_arm sha256"
mkdir -p $O
[ -e $O/stopc2.log ] && fail "$O/stopc2.log exists (one run per directory)"
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0
LOG=$O/stopc2.log
quiet() {
  for i in $(seq 1 90); do
    L=$(cut -d' ' -f1 /proc/loadavg)
    if awk "BEGIN{exit !($L < 1.0)}"; then echo "load $L ok $(date -Is)" >> $LOG; return 0; fi
    sleep 20
  done
  echo "VOID: load still $L after 30 min (not alone) $(date -Is)" >> $LOG; exit 3
}
echo "start $(git rev-parse --short HEAD) code $CODE arm $ARM $(date -Is)" > $LOG
NAT=$([ "$ARM" = python ] && echo off || echo "$ARM")
quiet
OMP_NUM_THREADS=1 timeout 1800 $PY scripts/leaf_sibling_build.py --rule empirical --mask --native $NAT --out $O/leaf_masked.json >> $LOG 2>&1
RC=$?; echo "leaf build masked rc=$RC $(date -Is)" >> $LOG; [ $RC = 0 ] || { echo "VOID: leaf build failed" >> $LOG; exit 4; }
for R in empirical uniform; do
  quiet
  OMP_NUM_THREADS=1 timeout 1800 $PY scripts/leaf_sibling_build.py --rule $R --native $NAT --out $O/leaf_$R.json >> $LOG 2>&1
  echo "leaf build $R rc=$? $(date -Is)" >> $LOG
done
for P in 96 48; do
  for ROW in chosen python; do
    if [ $ROW = chosen ]; then LA=$ARM; NR=rust; else LA=python; NR=off; fi
    quiet
    OMP_NUM_THREADS=4 timeout 3600 $PY scripts/nano_spike_v1.py --threads 4 --no-batched --leaf-batched --leaf-render-v2 \
      --head-shared --leaf-build $O/leaf_masked.json --leaf-arm $LA --native-raster $NR \
      --presets nano5 nano10 nano15 --beam 8 --children 16 --batches 16 --parts $P --views 4 --grids 4 \
      --out $O/spike_${ROW}_p$P.jsonl >> $LOG 2>&1
    RC=$?; echo "spike $ROW parts $P rc=$RC $(date -Is)" >> $LOG; [ $RC = 0 ] || { echo "VOID: spike failed" >> $LOG; exit 4; }
  done
done
echo "done $(date -Is)" >> $LOG
$PY scripts/stopc2_verdict.py $O --arm $ARM >> $LOG 2>&1
