#!/usr/bin/env bash
# Senior only, AFTER the review: commit a worker's worktree, merge it, run its tests on the merge, push, clean up. Short output.
# scripts/ops/merge_task.sh WORKTREE SLUG "worker (model effort)" "review words" TEST_FILE...
# The Judge pin (tests/test_judge_version.py) always runs: polyzero/judge/*.py is frozen.
# Failing tests: the merge commit stays local and unpushed, the worktree stays; fix on top or ask. Nothing is ever rewritten.
set -euo pipefail
W=$(realpath "$1"); SLUG=$2; WHO=$3; REVIEW=$4; shift 4
cd "$(dirname "$0")/../.."
case "$W" in "$HOME"/.t3/worktrees/polyzero-m2/*) ;; *) echo "not a T3 worktree: $W"; exit 2;; esac
[ "$(git branch --show-current)" = wip/m2 ] || { echo "not on wip/m2"; exit 2; }
[ -z "$(git status --porcelain)" ] || { echo "main checkout is not clean"; exit 2; }
[ $# -gt 0 ] || { echo "name the test files"; exit 2; }
B=$(git -C "$W" branch --show-current); [ -n "$B" ] || { echo "worktree has no branch"; exit 2; }
if git -C "$W" status --porcelain | grep -E 'targets/|\.pt$|\.env'; then echo "refusing these files"; exit 2; fi
CO="Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git -C "$W" add -A
git -C "$W" diff --cached --quiet || git -C "$W" commit -qm "task $SLUG by $WHO" -m "$CO"
git merge -q --no-ff "$B" -m "Merge task $SLUG (worker $WHO; $REVIEW)" -m "$CO" || { echo "CONFLICT: solve it, then run the tests"; exit 3; }
git diff --stat HEAD^1 | tail -1
# Test files that name a changed module and are not in the list: run them too (in the background if slow) before relying on the merge.
for f in $(git diff --name-only HEAD^1 -- '*.py' | grep -v '^tests/' | grep -v '__init__'); do
  grep -lwE "$(basename "$f" .py)" tests/test_*.py || true
done | sort -u | while read -r t; do case " $* " in *" $t "*) ;; *) echo "NOT RUN, names a changed module: $t";; esac; done
if env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 OMP_NUM_THREADS=4 timeout 1200 \
    /home/arjun/polyzero/.venv/bin/python -m pytest -q -W ignore tests/test_judge_version.py "$@" > out/ops/merge_test.log 2>&1; then
  tail -1 out/ops/merge_test.log
else
  tail -15 out/ops/merge_test.log; echo "TESTS FAIL: not pushed, worktree kept"; exit 4
fi
git push -q origin wip/m2
git worktree remove --force "$W" && git branch -qd "$B"
echo "merged $SLUG, pushed $(git rev-parse --short HEAD)"
