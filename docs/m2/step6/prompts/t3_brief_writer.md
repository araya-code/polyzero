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
