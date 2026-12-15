# Task doc_check: find what is wrong or out of date in our working documents (a report, no edits)

Documents: AGENTS.md, CLAUDE.md, docs/DELEGATION.md, docs/MODEL_ROTATION.md, docs/START_PROMPT.md, docs/WATCHER.md,
docs/NEXT_SESSION_PROMPT.md and the top RESUME HERE block of docs/HANDOFF.md.
Write one file, `docs/m2/doc_check.md`, with three tables. Change no other file.
1. **Broken references.** Every file path, script name, command-line option, test file and config key named in the documents:
   does it exist in this worktree? List only those that do not: `document:line | text | what is there instead, or "nothing"`.
   Paths outside the worktree (/home/arjun/..., ~/...), `out/`, `targets/h1` and `targets/h2` are not checked: do not open
   them; count them in one line.
2. **Contradictions.** Two places that give different rules, numbers or orders for the same thing:
   `A document:line "exact quote" | B document:line "exact quote" | which is newer, by git log or a date in the text`.
3. **Out of date.** Statements that the repository disproves (for example "not written yet" for a file that exists):
   `document:line "exact quote" | evidence: file:line or commit`.
Rules: quote exactly, with the correct line number; check each row again before you finish; no opinions about style; if you are
not sure, put the row in a last table "unsure". An empty table is a fine result: do not invent rows.
Check: every `document:line` in the report contains its quote (write a short script in out/, run it, and show its output).
