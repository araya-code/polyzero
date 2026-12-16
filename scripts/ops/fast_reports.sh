#!/usr/bin/env bash
# Senior: 200-seed reports of a writer's kinds on the exact fast Judge paths (D56), one kind after the other.
# scripts/ops/fast_reports.sh DEST SLUG KIND...     start it with nohup; one line per started / finished kind.
# The run folder ~/pz-fast/SLUG is HEAD of wip/m2 (no targets, no docs) plus the set's files, so it tests what the merge will hold.
# Reports: ~/pz-fast/SLUG/out/parts/KIND, with code hashes: `python -m polyzero.gen.report --merge` joins them after the merge.
set -euo pipefail
DEST=$(realpath "$1"); SLUG=$2; shift 2
REPO=$(cd "$(dirname "$0")/../.." && pwd); PY=/home/arjun/polyzero/.venv/bin/python; RUN=$HOME/pz-fast/$SLUG
mkdir -p "$RUN"
git -C "$REPO" archive HEAD polyzero native pyproject.toml | tar -x -C "$RUN"
mkdir -p "$RUN/native/target/release"; cp "$REPO/native/target/release/libpz_native.so" "$RUN/native/target/release/"
for k in "$@"; do cp "$DEST/polyzero/gen/kinds/$k.py" "$RUN/polyzero/gen/kinds/"; done
cp "$DEST/polyzero/gen/parts_$SLUG.py" "$RUN/polyzero/gen/"
cd "$RUN"
export PYTHONPATH=$RUN OMP_NUM_THREADS=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
$PY - <<'P'
from pathlib import Path
d = Path("polyzero/gen/kinds"); n = sorted(p.stem for p in d.glob("*.py") if p.stem != "__init__")
(d / "__init__.py").write_text("from . import " + ", ".join(n) + "\n\nKINDS = {m.KIND: m for m in (" + ", ".join(n) + ",)}\n")
P
$PY -c "from polyzero import native; from polyzero.gen import registry; assert native.lib() is not None, native.why_not(); print(len(registry()), 'kinds')"
mkdir -p out/logs out/parts
for k in "$@"; do
  echo "START $k $(date +%T)"
  rc=0; timeout 14400 $PY -m polyzero.gen.report --kinds "$k" --out "out/parts/$k" --workers 4 --judge-raster native --judge-hidden native > "out/logs/$k.log" 2>&1 < /dev/null || rc=$?
  echo "END $k rc=$rc $(date +%T) $(tail -n1 "out/logs/$k.log" | cut -c1-130)"
done
