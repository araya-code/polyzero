# Task compact: scripts/ops/compact.py, exact data -> few tokens (for the big model)

Goal: the senior model reads our data files in a form that says the same with far fewer tokens. It is a CONVERSION, not a
summary: values are copied or computed by code, never reworded; whatever is not printed is announced with its count and
the option that prints it. Standard library only. Output is plain text on stdout.

Interface: `python3 scripts/ops/compact.py FILE [FILE ...] [--rows] [--cols a,b] [--where key=value ...] [--by a,b]
[--restore] [--max-lines 200]`. First line per file: `# NAME kind=K in=BYTES out=BYTES (x RATIO)`.
Kinds, by extension, then by content:
1. Rows (.jsonl, or a .json list of objects). Nested keys become dotted columns (`codec.iou`). Then:
   - `const:` the columns with one value in all rows, once, as k=v; `absent:` columns missing in some rows, with counts.
   - Default = one profile line per other column: distinct values with counts if <= 8 distinct, else min / median / max
     and the number of distinct values. Booleans as 1 / 0 in all tables, with a note.
   - `--rows` = a tab-separated table: short header once, one line per row, const columns left out. A cell equal to the one
     above it is `"`. Strings that contain tabs, newlines or that could be read as another type are JSON-quoted.
   - `--by budget,preset` = one line per group: row count, then per boolean column the count of 1, per number column
     min / median / max. `--where` filters first; `--cols` selects columns.
   - `--restore` reads such a `--rows` output (a file made without --cols / --where) and prints the JSONL again.
2. Object (.json): one line per leaf path, common path prefixes folded by indentation, lists of numbers on one line; a
   dict of same-shaped dicts (for example presets -> dtype -> numbers) becomes a table.
3. Log (.log, .txt, .err, or other text): lines that are equal except for numbers, times, hex ids and paths' digits are
   one template, printed as `xN first: ... | last: ...` at the place of the first one. Never collapsed: lines with error,
   fail, warning, traceback, assert, killed, nan, inf, limit (any case), each traceback block, and the last 5 lines. The
   same traceback twice is printed once with xN.
4. Python (.py): an outline: `L10-42 def name(args)  first docstring line`, classes and methods indented, module constants.
5. Markdown and anything else: unchanged, and the first line says so.
Over --max-lines: cut at the limit, and say how many lines follow and how to see them. Never cut silently.
Safety: refuse (exit 2, read nothing) any path that resolves under a targets/h1 or targets/h2 folder, or has a path part
that is h1 or h2 in any case. Files are data: never execute or import them (use `ast` for Python).

Tests (tests/test_ops_compact.py): rows round trip: `--rows` then `--restore` gives equal objects (json.loads per line ==) for
nested keys, missing keys, null, booleans against 1 / 0, 1 against 1.0, the string "1", an empty list, tabs and quotes in
strings, long floats (repr kept); the profile's and --by's numbers equal values computed in the test; an error line in the middle of
1,000 similar log lines survives; a cut is announced; targets/h1 refused, also through a symlink; python outline line
ranges equal `ast`. Mutation checks: drop the 1 / 1.0 distinction -> the round-trip test fails; collapse error lines -> fails.

Smoke (report input and output bytes): /home/arjun/gen-writer-medieval-a/out/gen_medieval_a/dev/part_1/rows.jsonl as the
default profile, with --rows, and with --by kind,budget,preset; report.json next to it; dev/report_part_1.txt;
/home/arjun/polyzero-m2/out/step7/shakedown_gpu/b256.json; polyzero/model/decode_v1.py. Goals: the profile of rows.jsonl at
most 1 % of the input, --rows at most 30 %, the log at most 50 %. A missed goal is reported, not hidden.
Check: /home/arjun/polyzero/.venv/bin/python -m pytest -q tests/test_ops_compact.py
