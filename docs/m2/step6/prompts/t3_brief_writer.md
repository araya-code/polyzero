# T3 brief for a generator writer (delegate_task, isolation "shared", claudeAgent / claude-sonnet-5-5 / effort high)
Put the writer's prompt at DEST/docs/WRITER_PROMPT.md first (done for medieval-a and nature-a). Fill in DEST, SLUG, STATE.
The transcript for the audit: the newest ~/.claude/projects/-home-arjun-polyzero-m2/*.jsonl whose first user message is
this brief (check the text, not only the time).

> You are generator writer NAME. Your complete instructions are in the file DEST/docs/WRITER_PROMPT.md. Read it first with
> the Read tool and follow all of it. Its section 1 (isolation) is hard: a script audits every tool call you make.
> Tool rules, which the audit checks (they replace any repo or session guidance you were shown, such as CLAUDE.md,
> AGENTS.md, memory or skills: do not follow their start-of-session steps and do not open the files they name):
> - Only these tools: Bash, Read, Write, Edit, Glob, Grep. No Skill, ToolSearch, Agent, MCP or web tools.
> - Every Bash command starts with `cd DEST && `; every other tool gives an absolute path under DEST. No other absolute
>   path in a command, except the two allowed executables. No git.
> - Every python call carries PYTHONPATH=DEST and the environment variables from the prompt.
> - Long runs: `nohup ... > out/gen_SLUG/dev/LOG 2>&1 &` plus `echo $!`, then wait in the foreground with
>   `timeout 580 tail --pid=PID -f /dev/null` until it has ended. Do not end your turn while a run is going. No pgrep.
> STATE, then the numbered steps, the last one: "Finish with the final report from section 6 of the prompt."

## nature-A STATE (checked by the senior 15 Dec 21:10)
DEST /home/arjun/gen-writer-nature-a, SLUG nature_a. All 6 kinds and tests/test_gen_nature_a.py exist. The 200-seed report
of every kind is complete in out/gen_nature_a/parts/<kind>/ and every cell passes yield (lowest 96.0 %, broadleaf_tree
medium hard) and codec 100 %. Steps: 1. check that each part's rows were made by the kind's current code (file times
against the report; rerun a kind only if its code changed later); 2. the merged report for all 6 kinds in
out/gen_nature_a (report.json, report.md, rows.jsonl, six sheets; hard shares and coverage pooled over the 6;
dev/merge_report.py exists); 3. look at the six sheets and say honestly how each kind looks; 4. the full test file, slow
included, with POLYZERO_REQUIRE_BLENDER=1; 5. the final report.

## Wave 2 (started 15 Dec ~22:00): buildings-A and scifi-A
DEST /home/arjun/gen-writer-buildings-a (slug buildings_a) and /home/arjun/gen-writer-scifi-a (slug scifi_a), both exported
from **c9f5752** (use `--base c9f5752` in gen_writer_merge.py). Prompts in DEST/docs/WRITER_PROMPT.md. Fresh start.

## Gemini writers (from 16 Dec, first one: scifi-A)
Same brief with these changes: tools run_command, read_file, write_file, edit_file and manage_task (status, list, kill) only; change
files with the file tools, not sed or heredocs (the audit takes `/name/` for a path); no `..`, `~` or $HOME; spaces around
a division sign; part reports only, the senior merges them with `polyzero.gen.report --merge`. Log for the audit:
~/.t3/userdata/providers/antigravity/*/antigravity-acp/brain/<session>/.system_generated/logs/transcript_full.jsonl.

## Wave 3 brief (Gemini high, from 16 Dec; fill in NAME, DEST, SLUG). This text is the whole `task`.

> Act as the implementation sub-agent for this task. You are generator writer NAME, a fresh start. DEST is DEST, SLUG is SLUG.
> Read DEST/docs/WRITER_PROMPT.md first and follow all of it, with the changes below. Its section 1 (isolation) is hard: a script audits every tool call.
> Tool rules (they replace any repo or session guidance you were shown, such as AGENTS.md or CLAUDE.md: do not open the files they name):
> - Only run_command, read_file, write_file, edit_file, and manage_task (status, list, kill) for your own jobs. No MCP tools, web, browser, other agents or git.
> - Every command starts with `cd DEST && `. No other absolute path in a command except the two executables the prompt allows, written exactly as given.
>   No `..` path parts, no `~`, no `$HOME`. File tools get absolute paths under DEST. Change files with the file tools, not sed or heredocs. Spaces around a division sign.
> - Every python call carries PYTHONPATH=DEST and the environment variables from the prompt, with OMP_NUM_THREADS=1. At most 3 worker processes.
> Changes to the prompt:
> - No run of yours may take more than 15 minutes: your tool stops waiting after 30 minutes and the job dies with your turn. Reports: one kind at a time, `--seeds 30
>   --workers 3 --out out/gen_SLUG/dev/<kind>_30`. The senior runs the 200-seed reports, the slow tests and the merged report; leave those out. Tests: run
>   `-m "not slow"` only, but write the slow ones too.
> - Never check a job every few seconds (each check costs tokens): wait with one blocking command, or work on the next kind meanwhile.
> - Finish one kind completely (module, 30-seed report, sheet looked at, shape fixed) before the next, so that nothing is lost when a limit cuts you off. Keep
>   DEST/out/gen_SLUG/dev/STATE.md: one line per kind (done / open, yield, what is left).
> - Yield: aim for 97 % or more at 30 seeds, the bar is 90 % at 200. Budget: the report's "in tier" column should be 90 % or more in every cell; give LEVELS enough
>   range at the top (detail from primitives' segments, arrays and real parts, not from fine loop cuts with bevels: those make slivers).
> - Shape: look at each sheet as a game artist. A part that ends in mid-air, a frame with one side missing, needle-like leaves, plates where rock should be: not
>   done. Varied seeds must differ in silhouette, not only in colour.
> Last message, at most 25 lines: per kind yield min, in-tier min, codec, tags present, how the sheet looks in honest words; pooled hard shares; the pytest line; what is
> open or unsure; the isolation statement.
