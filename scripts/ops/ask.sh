#!/usr/bin/env bash
# Ask another model, with automatic fallback when one is out of usage. Any agent (Claude, Codex, OpenCode) runs this.
#   scripts/ops/ask.sh advisor QUESTION.md [SLUG]   read-only senior review; prompt = docs/m2/ADVISOR_PROMPT.md + QUESTION
#   scripts/ops/ask.sh second  QUESTION.md [SLUG]   a second opinion from a different family than the caller
# Answer: docs/m2/advice/<date>_<slug>.md, first line names the model and FINAL (Claude Opus) or PROVISIONAL (others).
# Order: env ASK_ORDER overrides, entries "tool:model:effort" (tools: claude, gemini, codex, opencode) separated by spaces.
# Tools: claude (Claude Code), gemini (~/.gemini/bin/agy, Antigravity), codex, opencode.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
ROLE=${1:?role: advisor|second}; Q=${2:?question file}; SLUG=${3:-$(basename "$Q" .md)}
[ -f "$Q" ] || { echo "no question file $Q" >&2; exit 2; }
case "$ROLE" in
  advisor) DEF="claude:opus:xhigh gemini:gemini-4-hydrogen-xhigh: codex:gpt-6.3-astra:xhigh opencode:opencode/deepseek-v4-pro:" ;;
  second)  DEF="gemini:gemini-4-hydrogen-high: codex:gpt-6.3-astra:high claude:opus:high opencode:opencode/deepseek-v4-pro:" ;;
  *) echo "role: advisor|second" >&2; exit 2 ;;
esac
ORDER=${ASK_ORDER:-$DEF}
OUTDIR="$ROOT/docs/m2/advice"; mkdir -p "$OUTDIR"
OUT="$OUTDIR/$(date +%Y%m%d_%H%M)_${SLUG}.md"
TMP=$(mktemp); trap 'rm -f "$TMP" "$TMP.p"' EXIT
{ cat "$ROOT/docs/m2/ADVISOR_PROMPT.md"; echo; echo "---"; echo "Role: $ROLE. Repo: $ROOT. Question:"; echo; cat "$Q"; } > "$TMP.p"

run() {  # tool model effort -> answer in $TMP, exit status
  local tool=$1 model=$2 effort=$3
  case "$tool" in
    claude) timeout 2700 claude -p --model "$model" ${effort:+--effort "$effort"} \
              --allowedTools "Read,Grep,Glob,Bash" < "$TMP.p" > "$TMP" 2>&1 ;;
    codex)  timeout 2700 codex exec -m "$model" ${effort:+-c model_reasoning_effort="$effort"} -s read-only \
              -C "$ROOT" --skip-git-repo-check -o "$TMP" - < "$TMP.p" > /dev/null 2>&1 ;;
    gemini) timeout 2700 "$HOME/.gemini/bin/agy" --model "$model" --mode plan --add-dir "$ROOT" \
              -p="$(cat "$TMP.p")" > "$TMP" 2>&1 ;;  # effort is in the model id (gemini-4-hydrogen-<effort>)
    opencode) timeout 2700 "$HOME/.opencode/bin/opencode" run -m "$model" "$(cat "$TMP.p")" > "$TMP" 2>&1 ;;
    *) return 9 ;;
  esac
}

for e in $ORDER; do
  IFS=: read -r tool model effort <<< "$e"
  echo "ask: trying $tool $model ${effort:-default}" >&2
  if run "$tool" "$model" "$effort" && [ -s "$TMP" ] && \
     ! grep -qiE "hit your .*limit|usage limit|rate limit|quota exceeded|insufficient (credit|balance)" "$TMP"; then
    status=PROVISIONAL; [ "$tool" = claude ] && [[ "$model" == *opus* ]] && status=FINAL
    { echo "<!-- answered by $tool $model ${effort:-default} | $status | $(date -Iseconds) -->"; cat "$TMP"; } > "$OUT"
    echo "$OUT"; exit 0
  fi
  echo "ask: $tool $model failed or out of usage, next" >&2
done
echo "ask: every model failed; queue the question in docs/m2/ADVISOR_QUEUE.md" >&2; exit 1
