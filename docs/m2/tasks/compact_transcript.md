# Task compact_transcript: a transcript mode for scripts/ops/compact.py

Goal: the senior sees what a worker did without reading its whole log. `compact.py FILE.jsonl --transcript [--full N]`.
A conversion, not a summary: nothing is reworded; everything left out is counted.

Input: JSON Lines. Relevant rows: `type` is "user" or "assistant"; `message.content` is a string, or a list of blocks:
`{"type":"text","text":...}`, `{"type":"thinking","thinking":...}`, `{"type":"tool_use","id":...,"name":...,"input":{...}}`,
`{"type":"tool_result","tool_use_id":...,"content": string or list of {"type":"text","text":...},"is_error":bool}`.
`timestamp` (ISO) may be present. Rows of any other type are counted by type in the first lines, never printed.

Output, one entry per block, in file order, numbered `#12` (line number in the file), with the time as HH:MM:SS if present:
- user text and assistant text: in full. thinking: only its length in characters.
- tool_use: the name and its input as `key=value`; `command` strings in full; other strings over 200 characters cut to the
  first 160 with `...(+N chars)`.
- tool_result: matched to its tool_use by id, printed right after it: `ok` or `ERROR`, the byte count, then the first 3 and
  last 3 lines (`... N lines ...` between them). An ERROR result is printed in full up to 40 lines.
- `--full N` prints the entry of file line N with nothing cut.
- Last lines: the count per tool, errors, total characters left out.
The usual first line, `--max-lines` and the h1/h2 path refusal apply as in the other modes. A row that is not valid JSON is
counted and its line number shown; it never stops the run.

Reuse the helpers in the script (`_lines`, `_render_file`, ...). Change nothing in the other modes.
Tests (append to tests/test_ops_compact.py; build the transcripts inside the test): order and matching by id, two tool calls
in one message, an error in full, cut strings announce the exact number of characters, --full, unknown row types counted,
a broken line. Do not read any real transcript: they lie outside your worktree and are private.
Mutation checks: match results by order instead of id -> a test fails; drop an ERROR line -> a test fails.
Check: /home/arjun/polyzero/.venv/bin/python -m pytest -q tests/test_ops_compact.py
