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
3. Commit that too. Do not push unless Arjun asked in this session.

## Hard rules (break none; if a task seems to need it, stop and write the question in docs/m2/ADVISOR_QUEUE.md)
- **Held-out isolation.** `targets/h1/` and `targets/h2/` are never opened, printed, grepped or summarised by an agent.
  Exclude them from every search (`grep -r --exclude-dir=h1 --exclude-dir=h2`, `rg` already skips them via `.ignore`).
  Never read raw rows or logs of H1/H2 runs; Arjun runs those scripts himself and they print counts only.
- **Never lower a bar** or change a metric after seeing a result (R1). Pre-register rules in `docs/DECISIONS.md`
  before measuring. The exact verifier is final. Negative results go to `docs/APPROACHES.md`.
- **Speed changes are exact** (same bytes) and keep the old path (R2).
- **Git:** branches `wip/*` only. No force-push, no history rewrite, no `git stash pop` (shared stash). Push only when
  Arjun asks. Never handle Arjun's credentials or tokens.
- **Python** `/home/arjun/polyzero/.venv/bin/python`. Always `PYTHONHASHSEED=0`.
- **CPU jobs and pytest hide the GPU and carry a timeout:**
  `CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 timeout 1200 <python> -m pytest -q tests/...`
- **Background jobs:** start with `nohup ... > LOG 2>&1 &`, note the PID, and attach `scripts/ops/watchdog.sh LOG PID`
  (exit 3 = the log stopped growing for 30 min = stalled). Wait by PID (`while kill -0 PID; do sleep 60; done`), never by
  `pgrep -f`. At most 2 CPU-4 jobs at once; timing runs alone at load < 1. Keep the PC busy: never leave it idle.
- **No new dependencies** without Arjun's yes (the app must stay light for low-end PCs).
- **Quality first:** never trade model quality for convenience. All 4 families. Colour is a structure hint only;
  cIoU is report-only.
- Tests that guard a fix must fail on the old code (mutation-check them).

## Decisions and the advisor
Claude sessions have a read-only `advisor` agent (`.claude/agents/advisor.md`, effort xhigh). Other tools do not. The
gate protocol in `docs/MODEL_ROTATION.md` ("Decisions without the advisor") replaces it: queue the question in
`docs/m2/ADVISOR_QUEUE.md`, keep working on non-blocked tasks, and never take an irreversible step (a freeze, a STOP
gate's one look, a pre-registration change, a merge of writer code) on a provisional ruling.

## Map
- `polyzero/` package (kernel, IR, judge, gen, model). `scripts/` tools. `tests/` pytest. `docs/m2/` milestone-2 work.
- `docs/DECISIONS.md` decisions (D-numbers), `docs/APPROACHES.md` what worked/failed, `docs/M2_PLAN_DRAFT.md` plan.
- `out/` (git-ignored) run outputs; `*.pt` checkpoints are git-ignored.
