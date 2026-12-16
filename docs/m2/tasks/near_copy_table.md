# Task near_copy_table: report-only table for STOP D (D58 point 13)
Write `scripts/near_copy_table.py` and `tests/test_near_copy_table.py`. Nothing else changes.
- Input: `--manifest`, `--programs`, `--split val_a|val_b|test` (queries), `--rows STOP_D_ROWS.jsonl` (optional for val_a, REQUIRED for test:
  refuse `test` unless the file exists and has exactly one row for each test program), `--workers`, `--out DIR`. Refuse any path that
  `polyzero.model.inputs.refuse_held_out` refuses. References are always the train split.
- For each query: the highest Judge v1 mean orbit IoU (res 128, rig and views of the QUERY, as STOP D does) over all train programs of the same kind and
  budget. Exact, not a sample. Reuse the bit-packed popcount stage of `scripts/gen_contamination.py` (Stage A is exact there: read
  docs/m2/step6/contam_calibration.md and check that its rig matches the rule here; if it does not, render in the query's rig). Pack
  silhouettes per reference once where the rig allows; say in the report what it costs for 2,000 queries x 400 references.
- Output: rows.jsonl (program id, best reference id, IoU), table.json and table.md: bands [0,.80), [.80,.90), [.90,.95], (.95,1]: count, share, mean
  `iou` of the STOP D rows (failure = 0; "-" without rows), all and per family. Provenance as the other step-7 scripts write it.
- Resumable is not needed. Deterministic: the same bytes for any worker count. No GPU.
- Tests (small, under 60 s): band edges .80 / .90 / .95 fall as written; identical program in train gives 1.0; result equals a brute-force loop over
  `Judge` mean orbit IoU on a tiny set; only the same kind AND budget count; `test` without complete rows is refused; held-out paths are refused;
  1 and 3 workers give equal files.
Report: at most 25 lines: files, tests run with the result, cost estimate, anything uncertain.
