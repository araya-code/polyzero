# Task gen_report_merge: the generator report can be built from part runs

Why: a 200-seed report of six kinds takes longer than one 2-hour command. Both wave-1 writers ran the kinds in parts and each
wrote its own merge script. That code decides whether bars are met, so it belongs in `polyzero/gen/report.py`, tested once.

1. A normal run also stores in report.json, per kind, the sha256 of the code it used: the kind's module, every
   `polyzero/gen/parts_*.py` that module imports, and grammar.py (field `code`).
2. `python -m polyzero.gen.report --merge DIR[:kind,kind] DIR[:kind] ... --out OUT` builds report.json, report.md, rows.jsonl
   and the sheets from part runs with the functions a normal run uses (`summarise`, `contact_sheets`, `markdown`); no
   second way to compute any number. `DIR:kind` takes only those kinds from DIR.
3. It refuses (exit 1, names the reason, writes nothing): a (kind, budget, preset, seed) that occurs twice; a cell whose seeds are not
   0..N-1 with the same N everywhere; a kind whose stored `code` is missing or differs from the code present now.
4. report.md gets one line per part: folder, kinds, rows. Throughput of a merged report is shown per part, never added up.
5. Small fixes in the same file: a hard share with n = 0 prints "n/a" and does not count as a miss; the pool lists name
   only kinds that have rows.
Nothing else changes: a normal run on the same seeds gives the same rows.jsonl bytes and the same verdicts as before (R2).

Tests (tests/test_gen_report_merge.py; few seeds, two small pilot kinds): two part runs merged = one whole run (rows as a
set, every number in the summary, verdicts); each refusal; n = 0 prints n/a.
Mutation checks: the duplicate check off -> a test fails; the code check off -> a test fails.
Files: polyzero/gen/report.py and the new test file only.
Check: /home/arjun/polyzero/.venv/bin/python -m pytest -q -W ignore tests/test_gen_report_merge.py tests/test_gen.py
