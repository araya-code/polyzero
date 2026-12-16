# Delegation: Claude Opus as senior reviewer, other models as workers (15 Dec 2026)

Goal: work never stops and Claude tokens go to design and review, not typing. The senior (Claude Opus; when Opus is
out, the next model in `ask.sh advisor` order, rulings PROVISIONAL) writes task specs, picks the worker, reviews,
merges. Workers build.

## Token order (Arjun, 15 Dec 22:50 and 16 Dec 01:35: strict)
Claude Opus is the LAST model that may run out of tokens; ChatGPT (Codex) is the second to last, because it is on the same level as
Opus. Work starts at the top of this list:
1. **Free OpenCode models**: small, clear jobs (docs/ops/free_models.md).
2. **Gemini, two accounts** (`antigravity` and `antigravity_2`, same model, each with its own limits): all normal work: code, tests,
   generator writers, sheets, reports, first reviews. Use the account with more room; switch when one is at its limit.
3. **Codex**: what needs its level: decoder, gates, data and training code, hard bugs, the first review of Gemini's critical code. Not
   for work that Gemini does as well. On 16 Dec it lost 49 % of a 5-hour window in half an hour: at most one `sol` high or `astra` at a
   time, and no new Codex task above 70 % of the window unless it unblocks the main path.
4. **Sonnet** only when Gemini and Codex cannot do the job or are at their limit, one at a time: it uses the same Claude limit as Opus.
5. **Opus** designs, advises, assigns work and judges reports; it does not type code, run long checks or read long files that
   another model can read for it. Under 50 % of a 5-hour window is the aim; above 70 % only reviews that unblock others; 90 % is
   the hard stop, not the plan. If all others are at their limit, wait for their reset; running jobs go on.

**Whose tokens matter most (Arjun, 16 Dec 01:40).** Save from the top, spend from the bottom, so that work never stops at a limit:
| save | account | why it matters in the long run | spend it on | never on |
|---|---|---|---|---|
| 1 | Claude (Opus, and Sonnet / Haiku share it) | the only senior: without it nothing is approved or merged | design, rulings, reading critical diffs | typing code, long logs, waiting, routine checks |
| 2 | ChatGPT (Codex) | same level as Opus: stands in for it, solves what others cannot | decoder, gates, training code, hard bugs, review of Gemini's critical code | anything Gemini does as well |
| 3 | Gemini, accounts 1 and 2 | the daily work force; two limits, so one can rest | generators, normal code, tests, first reviews | commands and small text jobs |
| 4 | Free OpenCode | costs nothing | small clear jobs, short reports, log tables | model, data, Judge, gate code; private data |
| - | the PC itself | no tokens at all | every long run, started from the senior's shell | - |

- **Weekly limits count more than 5-hour ones.** `scripts/ops/quota.sh` prints what is left per day. An account that uses more than its
  share gives its next tasks to the account below it. No new Sonnet worker while Claude's week is above 70 %.
- Gemini tends to poll a running job every 9 s even when told not to (twice on 16 Dec). Give it other work for that time in the brief, put all long reports in
  one nohup script, or leave them to the senior's shell.
- **A job over 25 minutes never runs in a Gemini worker** (16 Dec, cost two reports): its tool stops waiting after 30 minutes, the turn ends, and T3
  closes the whole process group. The 200-seed reports of a writer are run by the senior; the writer ends with the 30-seed sheets and the tests.
  T3 reports such a task as completed: read the last message, "waiting for it to finish" means it is not.
- A worker cut off by a limit keeps its files: the next burst continues from them.

**Effort (Arjun, 16 Dec): medium is the normal effort.** Every target names its effort. Low for commands, tables and text. High only where a
hidden fault would reach the model and tests might not show it, and the brief says why in one line:
1. decoder, kernel, Judge, legality, codec; 2. code of the final exam (STOP gates), dataset build and training maths; 3. the shapes
of new generator kinds (the model learns them); 4. a task that failed its review at medium. `xhigh` only after high has failed, or for a bug hunt before a
one-look run. `max` and `ultra` never. Part of a task that does not need high is cut off and given to a lower effort.

**Week budget (16 Dec; measured that night, recompute after each weekly reset).** A full 5-hour window costs about this share of a week: Claude
12 %, Codex 16 %, Gemini 25 %. With what is left until the resets this gives per day: Claude 5 % of the week (under half of one window),
Codex 16 % (one window), each Gemini account 13 % (half a window). So tokens, not the PC, are the limit. Therefore:
1. **The critical path first.** Tokens go only to what brings the real training nearer: generator waves, the three step-7 fixes, dataset,
   registration. Everything else waits. Then the GPU trains for a long time without tokens, and the limits come back.
2. **Work in bursts (Arjun, 16 Dec ~01:50; replaces "keep the PC busy" and "never idle").** While tokens are there, run as many useful tasks in
   parallel as the limits and the RAM allow. When they are used up, the PC rests until the next reset: no filler jobs, no electricity
   for work that brings nothing. Needed long runs (200-seed reports, dataset, training) may run in the pause.
3. **End of a burst:** write HANDOFF, tell Arjun in one line that the PC is free and until when. Always have the next burst's tasks specified, so
   that they all start at the reset. One task, one short brief, one report of at most 30 lines. A worker that reads the whole repo
   or checks a job again and again is stopped.
4. **The senior's own turns:** merges through `scripts/ops/merge_task.sh`, logs through compact.py, critical diffs once and in full, other
   tasks by their review report. No status messages without a decision in them.
5. **Order when a limit is near:** finish what runs, start nothing new there, go to the next account in the table; plan the heavy tasks right
   after a reset.

**First review by another model.** A finished task first goes to a reviewer from a different provider than its author (new
`delegate_task`, isolation "shared", the author's worktree path in the brief). The reviewer runs the Check, compares the
diff with the spec line by line, makes one mutation of its own and restores it, and reports in at most 25 lines: verdict,
findings (file:line + evidence), spec points not met, the three riskiest places. It fixes nothing. Findings go back to the
author's thread. The senior then reads the report and those places, and decides. **Quality guard:** for kernel, decoder,
Judge, legality, codec, gates, audits and training maths the senior still reads the whole diff. Only the senior merges.

## Loop (senior, in T3 Code: the standard way since 15 Dec evening)
1. **Quota:** `scripts/ops/quota.sh` (or `get_usage`). Pick workers from the account with room.
2. **Spec:** `docs/m2/tasks/<slug>.md`: goal, files, interface, tests, smoke, done criterion, one `Check:` line.
   A spec good enough that a mid-level engineer needs no questions. Design choices are made here, by the senior.
   **Commit it first**: a T3 worktree starts from this thread's last commit; uncommitted edits stay out.
3. **Delegate:** T3 tool `delegate_task` with `isolation: "worktree"`, the target from the table below and the brief
   from "T3 brief". At most 3 workers at once, on different files. At most two of them run CPU-4 jobs; the third one's
   brief says `OMP_NUM_THREADS=2` (AGENTS.md CPU rule). End the turn: the result wakes this thread.
   No watchdog, no polling, no `sleep` for a delegate. Put the task id and worktree path in HANDOFF.
4. **Review** when it ends (after the first review, see Token order): the report, then `git -C WORKTREE diff` and `git -C WORKTREE status`. Review against the spec
   and AGENTS.md: tests guard the behaviour (mutation-check one), reuse instead of copies, no bar changed, no held-out
   access, exactness where R2 applies. Run the Check yourself.
5. **Accept:** `scripts/ops/merge_task.sh WORKTREE SLUG "worker" "review words" TEST_FILES` (commits, merges --no-ff, runs the
   tests on the merge, pushes, removes the worktree). **Small findings** (a few lines): the senior fixes them before the merge.
   **Reject:** a NEW `delegate_task` whose brief holds the spec, the findings and the worktree path, or escalate.

**Full PC until Arjun says he is using it (Arjun, 16 Dec 01:10; replaces every earlier end time):** up to 6 workers and 5
CPU-4 jobs at once, plus one GPU job (32 threads, but only 30 GB RAM: keep 3 GB free). When he says he is using the PC, switch to
light load at once: the limits above (3 workers, 2 CPU-4 jobs), no GPU job, new jobs under `nice -n 19`. Timing runs still
run alone. Quotas still hold. **Plan by hardware first, then by tokens (Arjun, 16 Dec 08:50):** before a new task, count its report workers: at most 20 running in all (16 real cores), at
least 4 GB RAM available after it starts. When the CPU is full, start only tasks that need thinking and little CPU (reviews, code, specs). Long reports go one kind
at a time per lane; a job everybody waits for goes first. **Speed limit, measured 16 Dec 02:05:** 16 real cores and 30 GB RAM. All jobs
together hold at most 16 busy processes of 1 to 1.6 GB, each with OMP_NUM_THREADS set. Above that everything slows down: at load 43 a
test run had not finished after 11 minutes; at load 20 it took 2. So a burst is full at 16 processes, not at a number of tasks.

### T3 setup (files in this repo; T3 reads them from the commit a worktree starts from)
- `t3.json` + `.t3/sparse-checkout`: every T3 worktree is checked out WITHOUT `targets/h1` and `targets/h2`. If t3.json
  does not parse, T3 checks out everything and only logs a warning; `tests/test_t3_env.py` guards both files.
- `scripts/ops/t3_preflight.sh` runs when the worktree is created (the agent waits for it) and again as the worker's
  first command: repairs the sparse checkout, refuses if held-out files are present, builds the native kernel.
  A failed setup script does not stop the agent, so the brief makes the worker stop.
- The main thread keeps working in `/home/arjun/polyzero-m2` (local mode). Only workers get worktrees.

### T3 brief (fill in SLUG)
> You are a worker engineer on PolyZero. Work only inside your current directory (a git worktree). First run
> `bash scripts/ops/t3_preflight.sh`; if it does not print OK, stop and report it. Read AGENTS.md (all rules apply), then
> do the task in docs/m2/tasks/SLUG.md completely. Edit files only: no git commit, merge, push, branch, stash or
> worktree commands; the senior reviews and commits. Never open targets/h1 or targets/h2 in any checkout. Do not start
> other agents. Every python or pytest run uses exactly this form:
> `env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 timeout 1200 /home/arjun/polyzero/.venv/bin/python ...`
> Never end your turn while a job of yours is running: T3 kills every process of your session with the turn, also one started with
> nohup or setsid. Wait for it by PID, with one command that sleeps
> as long as your tool allows (never a check every few seconds: each check costs tokens). A run that needs more than 15 minutes
> is not yours: test it small, finish, and give the exact command in your report; the senior runs it.
> Never wait for a low machine load (other workers run): report speed with the load; the senior does the real timing.
> Earlier run data is read-only in /home/arjun/polyzero-m2/out/. The task's Check must pass before you finish. Your last
> message is the report: files changed, what you ran with results, mutation checks, anything unsure or not working.

### T3 targets (`providerInstanceId`, `model`, `options`)
| worker | target |
|---|---|
| `luna` | `codex`, `gpt-6-luna`, `reasoningEffort: medium` |
| `terra` | `codex`, `gpt-6.1-terra`, `reasoningEffort: medium` |
| `sol-medium` / `sol` | `codex`, `gpt-6.2-sol`, `reasoningEffort: medium` / `high` |
| `astra` | `codex`, `gpt-6.3-astra`, `reasoningEffort: high`, `xhigh` only after that failed |
| `sonnet` / `sonnet-high` | `claudeAgent`, `claude-sonnet-5-5`, `effort: medium` / `high` |
| `deepseek` / `deepseek-flash` | `opencode`, `opencode/deepseek-v4-pro` / `opencode/deepseek-v4.1-flash`, `variant: high` (small, clear tasks) |
| `muse-free` | `opencode`, `opencode/muse-ember-1.1-free` (`variant: high`): no cost |
| `deepseek-free` / `hy4-free` | `opencode`, `opencode/deepseek-v4.1-flash-free` (`variant: high`) / `opencode/hy4-flash-free` (`variant: high`): no cost (Arjun, 15 Dec) |
| `hydrogen` | `antigravity`, `gemini-4-hydrogen`, `thought_level` from the table below (full access in T3 allowed by Arjun, 15 Dec evening) |
| `hydrogen-2` | `antigravity_2`, the same model and options (second account, 16 Dec) |

### Pick the smallest model and effort that can do the job (Arjun, 16 Dec: strict)
| job | Gemini (`thought_level`), first choice | Codex, when its level is needed |
|---|---|---|
| run a command and report, tables, text fixes, renames (a free OpenCode model comes first) | low | `luna` low |
| small script or test with a complete spec, first review of a small tool (free model first) | low | `terra` low |
| normal code task, small fixes of a generator kind, first review of any code | medium | `sol` medium |
| new generator kinds; code of data, gates, audits or training, with a complete spec and named tests | high | `sol` medium |
| decoder, kernel, Judge, legality, codec | high | `sol` high |
| hard bug after a failed try, bug hunt before a one-look run, design question when Opus is out | xhigh | `astra` high, then xhigh |

- **Claude Haiku 5.5** (`claudeAgent`, `claude-haiku-5-5`, `effort` low/medium; Arjun's idea, 16 Dec): good for light work, but it uses the
  Claude account that Opus needs last. So: row 1-2 jobs that a free model failed and Codex / Gemini cannot take now.
- **Free OpenCode models** (tested 16 Dec, docs/ops/free_models.md): `muse-ember-1.1-free` or `deepseek-v4.1-flash-free` first, then `big-pickle`,
  `iceman-free`. The test jobs were short; judge the first longer result. They never decide quality: no model, kernel, Judge, data or gate work.
- **Long runs belong to the senior's shell** (Bash in the background: no tokens while it runs, one wake-up at the end). On 16 Dec a Gemini xhigh
  worker checked a 35-minute job every 9 seconds; three Gemini workers then hit the 5-hour limit together.
- Gemini: up to five workers per account in a burst; no new long task on an account above 80 % of its 5-hour window.
- A task that only waits for the network does not count towards the 6 workers.
- Start at the lowest row that fits. A task that fails its review goes up one row, with the findings in the brief.
- Less effort never means less checking: rows 4 to 6 get a first review by the other provider and Opus reads the whole diff.
- Always set the effort in the target; never leave the default, never use `max`, `ultra` or the `priority` tier.
- `luna` and `terra` are new here (their rows are an estimate): judge the first two results of each, then correct this table.

## Watcher (every 30 minutes, small model)
A T3 thread on `gemini-4-hydrogen` (`thought_level: low`) runs docs/WATCHER.md on a schedule: `scripts/ops/progress.py`
collects the facts, the model judges GOOD / WASTING / STUCK / WRONG, writes out/ops/progress.md, and messages the senior only when
something is wrong. Pause the schedule when nothing runs.
**Strict rule (Arjun, 15 Dec):** no worker runs unwatched, and the watcher reports every problem.
- The senior reads out/ops/progress.md first when it wakes. Older than 45 minutes while workers run = the watcher itself
  is broken: fix that first.
- A reported problem is handled before any new task starts: check the evidence, then steer the worker, restart it or stop
  it, and write one line about it in HANDOFF. The watcher only reports; it never repairs, and its word is not a review.

## Converter (Arjun, 15 Dec: convert data for the big model, do not summarise it)
Data files reach the senior through `scripts/ops/compact.py` (spec docs/m2/tasks/compact.md): rows become a profile or a
table, logs lose their repeated lines, JSON and Python become outlines. It is exact: code copies or computes every value.
- Use: `python3 scripts/ops/compact.py FILE` (profile), `--by kind,budget,preset` (one line per group), `--rows
  --cols a,b --where k=v` (exact cells), `--max-lines 0` (no cut; needed for `--restore`). Use it before any `cat` of data.
- `--transcript LOG.jsonl`: a worker's session as short lines; `--full N` prints the entry of file line N uncut.
- A format it does not handle: a small model (`opencode` / `opencode/deepseek-v4.1-flash`, or `antigravity` at
  `thought_level: low`) adds a converter to the script, with a test. It never retypes the numbers itself.
- Free text (long documents, transcripts): a small model rewrites it as compact facts: one fact per line, numbers, names
  and file:line copied exactly, nothing left out silently, and a last line that lists what was dropped.
- The senior always reads the original of: the diff it merges, the tests that guard a fix, and the numbers behind a gate,
  a freeze or a pre-registered rule.
OpenCode (Arjun, 15 Dec): use the **free** models (`deepseek-free`, `hy4-free`) for small, clear tasks where they save Claude
tokens. The paid ones (`deepseek`, `deepseek-flash`) have no balance: out. Free services may keep what they are sent, so
a free model works only in a sparse worktree (`isolation: "worktree"`, no held-out files) and its brief forbids every path
outside it: no transcripts, no ~/.claude or ~/.t3, no user details. No decoder, kernel, judge or decision work.
The senior reviews the result like any other.

## Fallback: delegate.sh (a senior outside T3)
`scripts/ops/delegate.sh WORKER docs/m2/tasks/<slug>.md <slug>` in the background, plus
`scripts/ops/watchdog.sh out/tasks/<slug>.log PID`. It makes `/home/arjun/pz-task-<slug>` on `wip/task/<slug>`, commits
the result as [unreviewed], runs the Check and writes `out/tasks/<slug>.summary`. Review `git diff wip/m2...wip/task/<slug>`,
then accept or reject as above. Hydrogen's headless runs failed on a denied command on 15 Dec; use it
through T3 instead, do not loosen the permissions in this script.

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
Workers never commit, merge, push, freeze, run STOP gates or held-out scripts, or change pre-registered rules. Worker
worktrees are sparse: `targets/h1` and `targets/h2` do not exist there.
