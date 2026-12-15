#!/usr/bin/env bash
# Prepare and check a worker worktree (T3 runs it on creation, t3.json; the worker runs it again as its first command).
#   bash scripts/ops/t3_preflight.sh      exit 0 = safe to work; anything else = stop, touch nothing, report it
# 1. Held-out isolation: targets/h1 and targets/h2 must be absent. T3 falls back to a FULL checkout when t3.json does
#    not parse, so the sparse patterns are applied again here before the check. Only existence is tested, never content.
# 2. Builds the native kernel (native/target is git-ignored, so a new worktree has none; std-only crate, offline).
set -u
WT=$(git rev-parse --show-toplevel) || exit 2
case "$WT" in
  "$HOME"/.t3/worktrees/*|/home/arjun/pz-task-*) ;;
  *) echo "preflight: $WT is not a worker worktree; nothing done" >&2; exit 2 ;;
esac
cd "$WT" || exit 2
held() { [ -e targets/h1 ] || [ -e targets/h2 ]; }
if held; then
  git sparse-checkout set --no-cone '/*' '!/targets/h1/' '!/targets/h2/' || exit 3
fi
if held; then echo "preflight: FAIL held-out files present in $WT" >&2; exit 4; fi
PY=/home/arjun/polyzero/.venv/bin/python
[ -x "$PY" ] || { echo "preflight: FAIL no python at $PY" >&2; exit 5; }
if [ ! -f native/target/release/libpz_native.so ]; then
  CARGO=$(command -v cargo || echo "$HOME/.cargo/bin/cargo")
  timeout 600 "$CARGO" build -q --release --offline --locked --manifest-path native/Cargo.toml || {
    echo "preflight: FAIL native build" >&2; exit 6; }
fi
echo "preflight: OK $WT at $(git rev-parse --short HEAD), held-out absent, native built"
