# Delegation: Claude Opus as senior reviewer, other models as workers (15 Dec 2026)

Goal: work never stops and Claude tokens go to design and review, not typing. The senior (Claude Opus; when Opus is
out, the next model in `ask.sh advisor` order, rulings PROVISIONAL) writes task specs, picks the worker, reviews,
merges. Workers build.

## Loop (senior)
1. **Quota:** `get_usage` (in Claude Code) or `scripts/ops/quota.sh`. Pick workers from the account with room.
2. **Spec:** `docs/m2/tasks/<slug>.md`: goal, files, interface, tests, smoke, done criterion, one `Check:` line.
   A spec good enough that a mid-level engineer needs no questions. Design choices are made here, by the senior.
3. **Delegate:** `scripts/ops/delegate.sh WORKER docs/m2/tasks/<slug>.md <slug>` in the background, plus
   `scripts/ops/watchdog.sh out/tasks/<slug>.log PID`. Up to 2 workers at once on different files (CPU rule).
4. **Review** when it ends: `out/tasks/<slug>.summary` (Check result, report), then
   `git diff wip/m2...wip/task/<slug>`. Review against the spec and AGENTS.md: tests guard the behaviour (mutation-
   check one), reuse instead of copies, no bar changed, no held-out access, exactness where R2 applies.
5. **Accept:** `git merge --no-ff wip/task/<slug>` into wip/m2 with a senior commit message (the [unreviewed]
   commit stays in history), `git worktree remove /home/arjun/pz-task-<slug>`, delete the branch.
   **Reject:** append review notes to the spec and re-delegate (same worktree continues), or escalate.

## Two ways to hand out a task (same spec file either way)
- **Automatic** (`delegate.sh`): Codex workers (`sol`, `astra`) and Claude workers (`sonnet`, `opus`). Tested: Sol
  delivered r6_gate first try.
- **Automatic Gemini** (`delegate.sh hydrogen`): sandboxed, with a command allow-list and read access to the venv and
  `out/` (the 3 failures on 15 Dec were the sandbox hiding the venv; fixed). If it fails, give the task to `sol`.
- **T3 thread** (optional, Arjun opens it): Gemini Hydrogen by hand. Arjun opens a Hydrogen thread with a worktree and pastes:
  `Read AGENTS.md, then do the task in docs/m2/tasks/<slug>.md completely and write .task_report.md.`
  The senior reviews that branch the same way.

## Worker choice
| task | first worker | if rejected twice |
|---|---|---|
| docs, run written commands, small scripts, test additions | `hydrogen` (Gemini 4 Hydrogen high) or `deepseek-free` | `sol` |
| feature code with a clear spec (scripts, harnesses, tools) | `sol` (GPT-6.2-Sol high) or `sonnet` | `astra` / `sonnet-high` |
| subtle code: decoder, legality, kernel exactness, training loop | `astra` (GPT-6.3-Astra xhigh) or `sonnet-high` | senior writes it (`opus`) |
| generator writers (step 6) | Claude subagents only (the audit reads Claude transcripts) | — |
| urgent, everything else out | `deepseek` (V4 Pro) | — |

## Quota rules for the senior (Claude 5-hour window)
- < 70 % used: normal: specs, reviews, small fixes the senior can make in a few lines.
- 70–90 % (30 % left): review only: read summaries and diffs, no large file reads; everything else is delegated.
- > 90 %: update HANDOFF RESUME HERE, commit, and leave running workers to finish (their branches wait for review).
- Weekly > 85 %: Opus only for gate rulings and reviews of subtle code; Sonnet reviews the rest.

## Rules that do not move
Workers never merge, push, freeze, run STOP gates or held-out scripts, or change pre-registered rules. Worker
worktrees are sparse: `targets/h1` and `targets/h2` do not exist there.
