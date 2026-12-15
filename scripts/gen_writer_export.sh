#!/usr/bin/env bash
# M2 step 4 (D45 R7, advisor 14 Dec): export ONLY the writer's allow-list from a commit of wip/m2 into a
# directory with no .git. Usage: scripts/gen_writer_export.sh [DEST] [REV]
set -euo pipefail
R="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-/home/arjun/gen-writer}"
REV="${2:-HEAD}"
[ -e "$DEST" ] && { echo "refuse: $DEST exists"; exit 2; }
mkdir -p "$DEST"
cd "$R"
git archive "$REV" polyzero examples docs/m2/kinds_v1.yaml tests/helpers.py tests/test_blender.py tests/test_gen.py pyproject.toml \
  | tar -x -C "$DEST"
# bench: keep only the four modules the writer needs
find "$DEST/polyzero/bench" -name '*.py' ! -name '__init__.py' ! -name target_features.py \
  ! -name contact_sheet.py ! -name refine_examples.py -delete
# spec excerpt: IMPLEMENTATION.md sections 2-4 (PolyIR, v1 rules, budget tiers, Judge)
git show "$REV:docs/IMPLEMENTATION.md" | awk '/^## 2\. /{on=1} /^## 5\. /{on=0} on' > "$DEST/docs/POLYIR_SPEC.md"
# config: drop features.quotas_h2 and the comment that names a prop of the 45
python3 - "$DEST/polyzero/configs/default.yaml" <<'PY'
import re, sys
p = sys.argv[1]; L = open(p).read().split("\n"); out = []; skip = False
for l in L:
    if re.match(r"^  quotas_h2:", l):
        skip = True; continue
    if skip and (l.startswith("    ") or l.strip() == ""):
        if l.strip() == "": skip = False; out.append(l)
        continue
    skip = False
    if "#" in l and re.search(r"\bH[12]\b|\bh[0-9]{2}\b", l.split("#", 1)[1]):
        l = l.split("#")[0].rstrip() + "  # (comment removed: names held-out props)"  # step 6: no H1/H2 prop names
    if "s_per_eval_cpu4:" in l:
        l = l.split("#")[0].rstrip() + "  # CPU-4 s/eval of the clocked stages (see DECISIONS; not exported)"
    out.append(l)
open(p, "w").write("\n".join(out))
PY
mkdir -p "$DEST/out/gen_pilot" "$DEST/polyzero/gen"
sha256sum "$DEST/docs/m2/kinds_v1.yaml" "$DEST/polyzero/model/actions.py"
echo "exported $REV ($(git rev-parse --short "$REV")) -> $DEST"
