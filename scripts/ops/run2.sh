#!/bin/bash
# D52 O2 keep run 2 (o2_log section 4). Checks the frozen list, the clean tree and that no run 2 happened before,
# then runs the UNCHANGED out/o2/keep.sh (3 interleaved reps, alone), copies its outputs to docs/m2/o2/run2/ and writes
# the pre-registered verdict (scripts/o2_run2_verdict.py). Exactly one run 2: refuses if docs/m2/o2/run2/keep.log exists.
cd /home/arjun/polyzero-m2
D=docs/m2/o2/run2
fail() { echo "REFUSED: $*" >&2; exit 2; }
[ -e $D/keep.log ] && fail "run 2 already ran"
[ -z "$(git status --porcelain --untracked-files=no)" ] || fail "dirty tree"
PY=/home/arjun/polyzero/.venv/bin/python
$PY - <<'EOF' || fail "frozen list"
import ast, hashlib, sys
from pathlib import Path
R = Path("/home/arjun/polyzero-m2")
want = {}
text = (R / "docs/m2/o2/o2_log.md").read_text()
block = text.split("**Frozen (sha256; any diff voids run 2):**")[1].split("```")[1]
for line in block.strip().splitlines():
    h, name = line.split("  ", 1)
    want[name.split(" (")[0].strip()] = h
def seg(names):
    t = (R / "polyzero/kernel/build.py").read_text()
    d = {n.name: n for n in ast.parse(t).body if isinstance(n, ast.FunctionDef)}
    return "".join(ast.get_source_segment(t, d[n]) for n in names).encode()
got = {}
src = hashlib.sha256()
for p in sorted((R / "native/src").glob("*.rs")):
    src.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
got["native/src/*.rs"] = src.hexdigest()
for f in want:
    if "/" in f and "*" not in f:
        got[f] = hashlib.sha256((R / f).read_bytes()).hexdigest()
got["build._native_step"] = hashlib.sha256(seg(["_native_step"])).hexdigest()
got["build._local"] = hashlib.sha256(seg(["_local"])).hexdigest()
got["build.apply + _apply + _clamped"] = hashlib.sha256(seg(["apply", "_apply", "_clamped"])).hexdigest()
bad = [k for k in want if got.get(k) != want[k]]
print("frozen:", len(want), "entries;", "differ:", bad)
sys.exit(1 if bad or len(want) != 15 else 0)
EOF
mkdir -p $D
echo "run2 $(git rev-parse --short HEAD) $(date -Is)" > $D/run2_meta.txt
bash out/o2/keep.sh
cp out/o2/keep.log out/o2/keep_rust_[123].json out/o2/keep_scalar_[123].json $D/
(cd $D && sha256sum keep.log keep_*.json > SHA256SUMS_run2)
$PY scripts/o2_run2_verdict.py $D | tee $D/verdict.txt
