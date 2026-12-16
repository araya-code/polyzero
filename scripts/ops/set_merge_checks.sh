#!/usr/bin/env bash
# Senior, after gen_writer_merge.py and before the commit: old kinds unchanged, distinct plain programs, dependent tests. ~20 min, start with nohup.
# scripts/ops/set_merge_checks.sh SLUG KIND...
cd "$(dirname "$0")/../.." || exit 1
SLUG=$1; shift; PY=/home/arjun/polyzero/.venv/bin/python
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 OMP_NUM_THREADS=4
REF=$(ls -v docs/m2/step6/kind_hashes_wave*.json | tail -1)
timeout 3000 $PY scripts/gen_kind_hashes.py compare "$REF"; echo "hash exit $? ($REF)"
timeout 1500 $PY scripts/gen_plain_hashes.py "docs/m2/step6/gen_$SLUG/plain_hashes.json" "$@"; echo "plain exit $?"
timeout 5000 $PY -u -m pytest -q -W ignore -m "not slow" tests/test_judge_version.py tests/test_gen.py tests/test_gen_report_merge.py \
  tests/test_canary_corrupt.py tests/test_fields.py tests/test_legality.py tests/test_finalize_identity.py tests/test_d55_value_weight.py; echo "pytest exit $?"
