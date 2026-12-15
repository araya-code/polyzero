# Model rotation: who does what (written by Claude Opus 5.5, 15 Dec 2026)

Arjun rotates between tools when a usage limit hits: Claude Code, Codex/ChatGPT, Gemini, OpenCode (DeepSeek and
others), all driven from T3 Code on the Linux PC, folder `/home/arjun/polyzero-m2`. The repo is the only memory:
`AGENTS.md` (rules) → `docs/HANDOFF.md` RESUME HERE (state) → this file (your tier).

## Tiers

| tier | models | may do | may not do |
|---|---|---|---|
| **A: architect** | Claude Opus | everything: design, model code, pre-registration, gate rulings, advisor calls, writer launch/audit/merge | — |
| **B: builder** | Claude Sonnet; GPT-5-family Codex/Thinking model at **High** (or Extra-high) reasoning; Gemini **Pro** (thinking on) | implement a task that HANDOFF or a plan already specifies; write tests; run jobs + watchdogs; fix failing tests; docs; act as **reviewer** of another model's work | decide a gate, freeze, pre-register a new rule, change a bar, merge writer code, add a dependency |
| **C: helper** | DeepSeek, Muse, Flash/mini models, any model in fast/low reasoning | run commands already written in HANDOFF, watch logs, report numbers, write docs, small test-only fixes | edit `polyzero/model/`, `polyzero/kernel/`, `polyzero/ir/`, `polyzero/judge/`, legality/codec/decoder code, any decision |

Use the strongest reasoning setting your plan allows; never a mini/flash/fast variant for tier B work.

## Decisions without the advisor (tier B and C)
A decision point is: a plan approval, a gate PASS/FAIL, a freeze, a new or changed pre-registered rule, a result that
misses a bar, or 2–3 failed attempts at one bug.
1. Append to `docs/m2/ADVISOR_QUEUE.md`: date, model, the question, the options, the evidence (files, numbers,
   commands), your recommended option. Commit it.
2. **Cross-model review** when the work cannot wait: open a fresh chat with a *different* tier-B model, paste
   `docs/m2/ADVISOR_PROMPT.md` plus the queue entry. Record its ruling under the entry as `PROVISIONAL (<model>)`.
3. Continue with work that does not depend on the answer. Provisional rulings may unblock reversible work only
   (code, tests, smoke runs). Irreversible steps wait for Claude Opus + the advisor: freezes, STOP C/D one-look runs,
   dataset `final` / manifest freeze, writer merges, anything touching held-out data.
4. The next Claude Opus session starts by ruling on every open queue entry (advisor at xhigh), then marks each
   `FINAL`.

## Claude Code: Opus or Sonnet as default?
- **Opus** for this stage (step 7 model code, codec freeze, STOP D, decoder/legality, any decision). These are the
  places where one wrong design costs days.
- **Sonnet** for runs, monitoring, docs, and the step-6 generator writers (a fixed prompt, a mechanical audit and the
  merge gate catch their mistakes). Switch to Sonnet when the Opus limit is low; switch back for decisions.

## Work split by track (what each tier can pick up now)
- Step-6 writers (generators, waves 1–4): **Claude only.** `scripts/gen_writer_audit.py` reads a Claude Code
  transcript (JSONL); other tools do not produce one. Writer dirs `/home/arjun/gen-writer-<family>-a`.
- Step-7 code (beam decoder 9(v), R6 regression gate, shakedown script): tier A or B, from the task list in HANDOFF.
- Runs of already-written scripts (p48 regression, raster_judge_equiv, codec field stats): tier B or C, one at a time,
  exactly as written in HANDOFF, with watchdog.
