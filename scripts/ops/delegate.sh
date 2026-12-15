#!/usr/bin/env bash
# Give one task to a worker model in its own git worktree; the senior (Claude Opus) reviews and merges.
#   scripts/ops/delegate.sh WORKER TASK.md SLUG
# WORKER: sol | sol-xhigh | astra | hydrogen | hydrogen-xhigh | sonnet | sonnet-high | opus | deepseek | deepseek-free
# TASK.md: what to build, files, interface, tests, done criterion; one line "Check: <shell command>" (run after).
# Worktree /home/arjun/pz-task-SLUG on branch wip/task/SLUG from wip/m2 HEAD, sparse: targets/h1 + h2 are absent.
# The worker edits files only; this script commits for it (trailer names the worker), runs Check, writes
# out/tasks/SLUG.summary. Nothing is merged or pushed: the senior reviews `git diff wip/m2...wip/task/SLUG`.
set -u
ROOT=/home/arjun/polyzero-m2
W=${1:?worker}; TASK=$(realpath "${2:?task file}"); SLUG=${3:?slug}
WT=/home/arjun/pz-task-$SLUG; BR=wip/task/$SLUG; LOG=$ROOT/out/tasks/$SLUG.log; SUM=$ROOT/out/tasks/$SLUG.summary
mkdir -p "$ROOT/out/tasks"; echo $$ > "$ROOT/out/tasks/$SLUG.pid"
case "$W" in
  sol) T=codex M=gpt-6.2-sol E=high ;;          sol-xhigh) T=codex M=gpt-6.2-sol E=xhigh ;;
  astra) T=codex M=gpt-6.3-astra E=xhigh ;;
  hydrogen) T=gemini M=gemini-4-hydrogen-high E= ;; hydrogen-xhigh) T=gemini M=gemini-4-hydrogen-xhigh E= ;;
  sonnet) T=claude M=sonnet E=medium ;;         sonnet-high) T=claude M=sonnet E=high ;;
  opus) T=claude M=opus E=high ;;
  deepseek) T=opencode M=opencode/deepseek-v4-pro E= ;; deepseek-free) T=opencode M=opencode/deepseek-v4.1-flash-free E= ;;
  *) echo "unknown worker $W" >&2; exit 2 ;;
esac
if [ ! -d "$WT" ]; then
  git -C "$ROOT" worktree add -q --no-checkout -b "$BR" "$WT" wip/m2 || exit 3
  git -C "$WT" sparse-checkout set --no-cone '/*' '!/targets/h1/' '!/targets/h2/' && git -C "$WT" checkout -q "$BR" || exit 3
fi
[ -e "$WT/targets/h1" ] || [ -e "$WT/targets/h2" ] && { echo "held-out files present in $WT: refusing" >&2; exit 4; }
cp "$TASK" "$WT/.task.md"
P=$(mktemp); trap 'rm -f "$P"' EXIT
cat > "$P" <<EOF
You are a worker engineer on PolyZero. Your directory is $WT (a git worktree on branch $BR). Work only inside it.
First read AGENTS.md (rules; they all apply). Then do the task below completely.
- Edit files only. Do not run git commit, merge, push, worktree or branch commands: the senior reviews and commits.
- Python /home/arjun/polyzero/.venv/bin/python. Every python/pytest run: GPU hidden, PYTHONHASHSEED=0, timeout, in
  exactly this form (start the command with env):
  env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 timeout 1200 /home/arjun/polyzero/.venv/bin/python ...
- One command per shell call: no cd, no pipes into other tools, no && chains (you are already in $WT).
- Run data from earlier runs is read-only at $ROOT/out/ (absolute paths).
- Run the task's Check command before you finish; it must pass.
- Finish by writing .task_report.md: what you changed (files), what you ran and its results, anything unsure.
  Keep the report honest: say what does not work.

TASK:
$(cat "$TASK")
EOF
# Gemini headless: terminal sandbox + this command allow-list (matched by command name), never skip-permissions.
GEM_ALLOW=$(python3 -c 'import json; c="env timeout ls cat head tail grep rg find wc sed diff mkdir git python3 pwd echo cd /home/arjun/polyzero/.venv/bin/python".split(); print(json.dumps({"permissions": {"allow": [f"command({x})" for x in c]}}))')
echo "delegate: $SLUG -> $T $M ${E:-} in $WT (log $LOG)"
cd "$WT"
case "$T" in
  codex)  timeout 10800 codex exec -m "$M" -c model_reasoning_effort="$E" -s workspace-write -C "$WT" \
            --skip-git-repo-check - < "$P" > "$LOG" 2>&1 ;;
  gemini) timeout 10800 "$HOME/.gemini/bin/agy" --model "$M" --mode accept-edits --sandbox --add-dir "$WT" --add-dir /home/arjun/polyzero/.venv --add-dir "$ROOT/out" --settings "$GEM_ALLOW" \
            -p="$(cat "$P")" > "$LOG" 2>&1 ;;
  claude) timeout 10800 claude -p --model "$M" --effort "$E" --permission-mode acceptEdits \
            --allowedTools "Read,Edit,Write,Grep,Glob,Bash" < "$P" > "$LOG" 2>&1 ;;
  opencode) timeout 10800 "$HOME/.opencode/bin/opencode" run -m "$M" "$(cat "$P")" > "$LOG" 2>&1 ;;
esac
RC=$?
LIMIT=$(grep -ciE "hit your .*limit|usage limit|rate limit|quota exceeded|insufficient (credit|balance)" "$LOG")
rm -f "$WT/.task.md"; REP=$ROOT/out/tasks/$SLUG.report.md
mv -f "$WT/.task_report.md" "$REP" 2>/dev/null
git -C "$WT" add -A && git -C "$WT" -c user.name="Arjun" commit -q -m "task $SLUG by $W ($M ${E:-}) [unreviewed]

Co-Authored-By: $W ($M) <noreply@worker>" 2>/dev/null
CHECK=$(grep -m1 '^Check:' "$TASK" | sed 's/^Check:[[:space:]]*//')
CRC=skipped
if [ -n "$CHECK" ]; then
  (cd "$WT" && CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 timeout 2400 \
     bash -c "$CHECK") > "$LOG.check" 2>&1; CRC=$?
fi
{ echo "slug $SLUG worker $W ($T $M ${E:-}) exit $RC limit_hits $LIMIT check_rc $CRC"
  git -C "$ROOT" diff --stat "wip/m2...$BR" | tail -15
  echo "--- check (tail)"; tail -5 "$LOG.check" 2>/dev/null
  echo "--- report"; head -c 4000 "$REP" 2>/dev/null; } > "$SUM"
cat "$SUM"
