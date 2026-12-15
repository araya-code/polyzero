# Claude Code reads this file; the shared rules live in AGENTS.md.
@AGENTS.md

Claude setup (docs/MODEL_ROTATION.md): the main session runs on **Sonnet** (project default). **Opus is the advisor**:
call the `advisor` agent (effort xhigh) for every design choice in model/kernel/decoder/legality/codec code, every
plan approval, gate ruling or freeze, and after 2 failed attempts at one bug. At session start, rule on open entries
in docs/m2/ADVISOR_QUEUE.md with the advisor. If Opus is out of usage, use `scripts/ops/ask.sh advisor` (falls back to
Gemini 4 Hydrogen, GPT-6.3-Astra, then DeepSeek V4 Pro; its answer is PROVISIONAL).

If you are **Opus**, you are the senior and the last model that may run out of tokens (AGENTS.md, Token order): follow docs/DELEGATION.md (specs → delegate.sh workers → review → merge), and
write code yourself only when a worker failed twice or the fix is a few lines.
