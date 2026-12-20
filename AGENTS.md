# PolyZero — rules for every AI agent (Claude, Codex/ChatGPT, Gemini, DeepSeek, any other)

PolyZero is an AlphaZero-style model that turns text/images into untextured, flat-colour low-poly 3D programs
(PolyIR YAML), runs on any PC (CPU paths always kept), and is held to exact Judge gates. Owner: Arjun.
Several models take turns on this repo. Each one continues from the last one's written state; none relies on chat memory.

## Start of every session (in order)
1. Working dir `/home/arjun/polyzero-m2`, branch `wip/m2`. Run `git status --short` and `git log --oneline -8`.
2. Read the top **RESUME HERE** block of `docs/HANDOFF.md`. It names the current task and the next command.
3. Read `docs/MODEL_ROTATION.md` and find what your model tier may do. Work only inside that tier.
4. Before touching a step, read its section of `docs/NEXT_SESSION_PROMPT.md` (full rules R1–R14, environment, history).
   Done when you can say which task you continue, which files it touches, and which test proves it.

## End of every session, or when your usage is running out
1. Commit all work, with a trailer naming your model: `Co-Authored-By: <model name> <noreply@...>`.
2. Rewrite the top RESUME HERE block of `docs/HANDOFF.md`: time (IST), model, what is done, what is running (PID + log),
   the exact next command, open questions. Older blocks get "(superseded)".
3. Commit that too and push `wip/m2` (see Git below).

## Night work (Arjun, 19 Dec; holds for every model and every future night)
When Arjun sleeps or is away, work never stops: chain the next stages yourself, keep the PC busy with useful jobs, keep the
watcher on, commit and push after each step. Stop only at a step that needs Arjun himself (held-out runs, credentials) or an
irreversible step without a FINAL ruling; then queue it, do the next useful thing, and write it in RESUME HERE for the morning.

## Hard rules (break none; if a task seems to need it, stop and write the question in docs/m2/ADVISOR_QUEUE.md)
- **Held-out isolation.** `targets/h1/`, `targets/h2/` and `out/sealed/` are never opened, printed, grepped or summarised by an agent.
  Exclude them from every search (`grep -r --exclude-dir=h1 --exclude-dir=h2 --exclude-dir=sealed`, `rg` already skips them via `.ignore`).
  Never compute or use the held-drop set or any per-kind / per-cell held count, e.g. by diffing the released dataset against
  candidates, topup rows or seen drops (D60).
  Never read raw rows or logs of H1/H2 runs; Arjun runs those scripts himself and they print counts only.
- **Never lower a bar** or change a metric after seeing a result (R1). Pre-register rules in `docs/DECISIONS.md`
  before measuring. The exact verifier is final. Negative results go to `docs/APPROACHES.md`.
- **Speed changes are exact** (same bytes) and keep the old path (R2).
- **Git:** branches `wip/*` only. No force-push, no history rewrite, no `git stash pop` (shared stash). The senior
  pushes `wip/m2` to origin after each reviewed merge and at session end (standing permission from Arjun, 15 Dec);
  workers never push, `main` is never pushed. Never handle Arjun's credentials or tokens.
- **Python** `/home/arjun/polyzero/.venv/bin/python`. Always `PYTHONHASHSEED=0`.
- **CPU jobs and pytest hide the GPU and carry a timeout:**
  `CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 timeout 1200 <python> -m pytest -q tests/...`
- **Background jobs:** start with `nohup ... > LOG 2>&1 &`, note the PID, and attach `scripts/ops/watchdog.sh LOG PID`
  (exit 3 = the log stopped growing for 30 min = stalled). Wait by PID (`while kill -0 PID; do sleep 60; done`), never by
  `pgrep -f`. At most 2 CPU-4 jobs at once (a dated exception in docs/DELEGATION.md wins); timing runs alone at load < 1. Work in bursts (docs/DELEGATION.md): much in parallel while tokens last, then the PC rests; no filler jobs.
- **No new dependencies** without Arjun's yes (the app must stay light for low-end PCs).
- **Token order (Arjun, 16 Dec; holds for all work in T3 Code).** Claude Opus is the last model that may run out of tokens, ChatGPT
  (Codex) the second to last. 1. Free OpenCode models do small, clear jobs. 2. Gemini (two accounts) does the normal work and
  first reviews. 3. Codex does what needs its level (decoder, gates, data, training code, hard bugs). 4. Sonnet only when Gemini and Codex
  cannot or are at their limit, one worker at a time. 5. Opus designs, advises, assigns, judges reports and merges; it writes code only when a worker
  failed twice or the fix is a few lines. Before any long job, Opus asks "can another model do this?" and delegates if yes. Use the
  smallest model and effort that can do the job; medium is the normal effort, high only for the four cases in docs/DELEGATION.md. Table and limits: docs/DELEGATION.md.
- **Quality first:** never trade model quality for convenience. All 4 families. Colour is a structure hint only;
  cIoU is report-only.
- Tests that guard a fix must fail on the old code (mutation-check them).

## Decisions and the advisor
A decision point is: a plan approval, a gate PASS/FAIL, a freeze, a new or changed pre-registered rule, a result that
misses a bar, a design choice in model/kernel/decoder/legality/codec code, or 2 failed attempts at one bug.
1. Write the question (options, evidence: files, numbers, commands; your recommendation) to a file, then run
   `scripts/ops/ask.sh advisor QUESTION.md SLUG`. It asks Claude Opus first and falls back automatically to
   Gemini 4 Hydrogen, GPT-6.3-Astra, then DeepSeek V4 Pro when one is out of usage. The answer lands in `docs/m2/advice/`; its first
   line says FINAL (Opus) or PROVISIONAL (any other model). Claude sessions may use their `advisor` agent instead.
2. A PROVISIONAL answer unblocks reversible work only (code, tests, smoke runs). Irreversible steps wait for a FINAL
   answer: freezes, STOP C/D one-look runs, dataset `final` / manifest freeze, writer merges, held-out runs. Add those
   to `docs/m2/ADVISOR_QUEUE.md` and keep working on something else.
3. Commit the question and the answer.

## Delegation
Claude Opus is the senior reviewer; other models work as delegated workers in their own sparse worktrees
(`docs/DELEGATION.md`: T3 Code's `delegate_task`, or `delegate.sh`). A worker edits files only, inside its worktree,
and reports in its last message (T3) or in `.task_report.md` (`delegate.sh`).

## Map
- `polyzero/` package (kernel, IR, judge, gen, model). `scripts/` tools. `tests/` pytest. `docs/m2/` milestone-2 work.
- `docs/DECISIONS.md` decisions (D-numbers), `docs/APPROACHES.md` what worked/failed, `docs/M2_PLAN_DRAFT.md` plan.
- `out/` (git-ignored) run outputs; `*.pt` checkpoints are git-ignored.
