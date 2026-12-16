# Task writer_audit_multi: audit Codex and Gemini writers as strictly as Claude writers

Why: generator writers are Claude-only for one reason: `scripts/gen_writer_audit.py` reads only Claude Code transcripts.
Claude tokens are the scarcest (docs/DELEGATION.md "Token order"), so other models must be able to write generators.

1. Find where T3 Code keeps the tool log of a Codex thread and of an Antigravity (Gemini) thread on this PC (for Codex also
   `~/.codex/sessions`). Read only logs of PolyZero worker threads, only their structure and tool calls. Never open login,
   token or config files. Write the format you found (field names, one short example each) into the script's docstring.
2. `gen_writer_audit.py` gets `--format claude|codex|gemini` (default claude, behaviour and output unchanged). A reader per
   format turns the log into the same list of calls (tool, command / path); the existing rules then run unchanged on it.
   A shell command's working directory counts as its `cd DEST`. No rule is relaxed for any model.
3. Fail closed: an unknown tool, an unknown record type that could hold a tool call, a line that does not parse, a log with
   no calls, or a log cut before its last message = violation, exit 1.
4. If a log lacks the full commands or file paths, the audit is impossible for that provider: say so with evidence and
   make the script refuse that format. Do not guess.

Tests (small logs built in the test, no real ones copied): for each format a clean log passes; a read outside DEST, a git
command, a web call, a write outside the write paths, an unknown tool and a cut log each fail. There is no test for the Claude reader yet: it
gets the same set.
Mutation check: ignore unknown tools -> a test fails.
Files: scripts/gen_writer_audit.py and tests/test_gen_writer_audit.py (new) only.
Check: /home/arjun/polyzero/.venv/bin/python -m pytest -q -W ignore tests/test_gen_writer_audit.py
