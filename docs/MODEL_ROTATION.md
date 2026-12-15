# Model rotation: who does what (Claude Opus 5.5, 15 Dec 2026)

All work runs from T3 Code on the Linux PC, folder `/home/arjun/polyzero-m2`. The repo is the only shared memory:
`AGENTS.md` (rules) → `docs/HANDOFF.md` RESUME HERE (state) → this file (your role). Accounts seen in T3 Code:
Claude Pro (Claude Code), ChatGPT Business (Codex), Google (Antigravity), OpenCode.

## Roles

| role | model (where) | setting | does |
|---|---|---|---|
| **Architect / advisor** | Claude Opus 5.5 (Claude Code `advisor` agent, or `ask.sh advisor`) | effort xhigh | design, plan approval, gate rulings, freezes. Its answers are FINAL. |
| **Main builder (Claude)** | Claude Sonnet 5.5 (Claude Code default for this repo) | default | step-7 code from HANDOFF, tests, runs, generator writers; calls the Opus advisor at every decision point |
| **Main builder (when Claude is out)** | GPT-6.2-Sol (Codex) | reasoning **high** | the same build work; decisions through `ask.sh advisor` |
| **Hard problems** | GPT-6.3-Astra (Codex) | reasoning **xhigh** | stuck bugs, design reviews when Opus is out (automatic fallback in `ask.sh`). It uses up quota fast: use it only for these. |
| **Second builder / reviewer** | Gemini 4 Hydrogen (Antigravity in T3) | thinking **Extra** | build work in parallel, review another model's diff, read long docs. Has the most free quota now. Also called automatically by `ask.sh` (`~/.gemini/bin/agy`). |
| **Last backup** | DeepSeek V4 Pro (OpenCode) | default | urgent work when everything else is out; last fallback in `ask.sh`. Runs commands already written in HANDOFF, docs, small test fixes. Leaves model/kernel/decoder/judge code and decisions to the others. |

Generator writers (step 6) are Claude-only: `scripts/gen_writer_audit.py` reads a Claude Code transcript.
This ends when docs/m2/tasks/writer_audit_multi.md is merged; then Codex and Gemini write generators (docs/DELEGATION.md, Token order).

## How the models call each other
- Build work: the senior thread uses T3's `delegate_task` (docs/DELEGATION.md, T3 targets). The scripts below stay for
  advice and for sessions outside T3.
- `scripts/ops/ask.sh advisor Q.md SLUG`: Claude Opus xhigh → Gemini 4 Hydrogen xhigh → GPT-6.3-Astra xhigh →
  DeepSeek V4 Pro, moving on
  automatically when one fails or is out of usage. Read-only review. Answer in `docs/m2/advice/`, marked FINAL (Opus)
  or PROVISIONAL.
- `scripts/ops/ask.sh second Q.md SLUG`: a second opinion, Gemini 4 Hydrogen high first, then Astra.
- `ASK_ORDER="tool:model:effort ..."` overrides the order (tools: claude, gemini, codex, opencode).
- Inside Claude Code, Sonnet calls the `advisor` subagent (Opus) directly.
- From Codex or OpenCode, the session must allow running commands with network (T3 "full access" mode), or the
  nested CLI cannot reach its service.

## Which one Arjun opens
1. Claude Code (Sonnet) while the Claude 5-hour window has room.
2. Claude out → Codex on GPT-6.2-Sol high, or Gemini 4 Hydrogen Extra (use Hydrogen first while its weekly quota is
   low-used).
3. Both out, or something urgent → DeepSeek V4 Pro in OpenCode.
Same start prompt for all (in docs/HANDOFF.md, "Start prompt"). Two models never edit the same files at the same time:
the second one works on a different HANDOFF task, or only reviews.
