#!/bin/bash
# D48(2) proof (e): glb_sha256 of the 7 + the 66 m1v2 refs, exported through Blender (its bundled numpy runs the
# kernel) with the old kernel (worktree at 3c4cd34) and the new one (wip/m2). Identical bytes = PASS.
set -uo pipefail
PY=/home/arjun/polyzero/.venv/bin/python; O=/home/arjun/polyzero-m2/out/m2/d48_glb; mkdir -p $O
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 OMP_NUM_THREADS=4
export POLYZERO_BLENDER=/home/arjun/polyzero/tools/blender/blender
for t in old:/home/arjun/polyzero-d48old new:/home/arjun/polyzero-m2; do
  tag=${t%%:*}; R=${t#*:}; mkdir -p $O/$tag
  (cd $R && PYTHONPATH=$R $PY - "$O/$tag" <<'PYEOF'
import sys, hashlib
from pathlib import Path
from polyzero.blender.run import compile_program
import polyzero
out = Path(sys.argv[1]); root = Path(polyzero.__file__).resolve().parents[1]
srcs = sorted((root / "examples").glob("*.yaml")) + sorted(Path("/home/arjun/polyzero-m2/docs/m1_8/ref_cpu16/progs").glob("*.yaml"))
with open(out / "glb_sha256.txt", "w") as f:
    for s in srcs:
        g = out / (s.stem + ".glb")
        try:
            compile_program(s, [g])
            f.write(f"{hashlib.sha256(g.read_bytes()).hexdigest()}  {s.stem}\n")
        except Exception as e:
            f.write(f"ERROR {type(e).__name__}  {s.stem}\n")
print("kernel from", root, "programs", len(srcs))
PYEOF
  ) > $O/$tag.log 2>&1
done
if cmp -s $O/old/glb_sha256.txt $O/new/glb_sha256.txt; then r=PASS; else r=FAIL; fi
echo "(e) glb_sha256 old vs new: $(wc -l < $O/new/glb_sha256.txt) programs, errors $(grep -c ERROR $O/new/glb_sha256.txt) -> $r" > $O/summary.txt
