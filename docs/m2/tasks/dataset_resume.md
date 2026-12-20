# Task: `build_dataset_v0.py candidates --resume` (keep finished cells after a shutdown)

Why: Arjun shuts the Linux PC down during the day. The candidates stage takes ~18 h (2 h 14 min silent plain probe, then
303 cells). Today's run (code 6fed2ef, args `candidates --judge-raster native --judge-hidden native --workers 8`,
out/dataset_v0) will be cut at ~cell 150. A restart opens candidates.jsonl with "w" and loses everything.

Facts (read scripts/build_dataset_v0.py): rows are written and flushed per cell (line ~470), each cell then prints
`cells i/N <s>s <cell>`; rows of a cell are deterministic in (code, args, cell, seeds); meta["code_sha256"] = _code_shas()
is read from disk only AT THE END; later stages refuse if _code_shas() changed (_verify_code_shas).

Do:
1. Add `--resume` to the candidates stage. It keeps the rows of every COMPLETE cell of an existing candidates.jsonl
   (complete = all its rows are present and the next cell's rows follow, or a progress record says so; when unsure,
   drop the last cell and recompute it). It reruns the plain probe (needed for the quota) and checks that the
   recomputed quota and cell list equal the ones implied by the kept rows; else refuse. Then it computes only the
   missing cells, appending in the same order, so the final candidates.jsonl is BYTE-IDENTICAL to an uninterrupted run.
2. From now on the stage writes `candidates.progress.json` at start (args, code_sha256 at start, cell list, quota) and
   updates it after each cell (cells done, sha256 of the file so far). `--resume` with a progress file checks args and
   code shas against it and refuses on any difference except scripts/build_dataset_v0.py itself (that file's old and
   new sha are both recorded).
3. Today's run has no progress file. Support `--resume --resume-base-commit <sha>`: every file in _code_shas() except
   scripts/build_dataset_v0.py must equal `git show <sha>:<path>` byte for byte, else refuse.
4. meta gets `"resumed": {"cells_kept": n, "partial_sha256": ..., "base_commit" or "progress": ..., "build_script_sha256":
   {"start": ..., "resume": ...}}`. A run without --resume writes exactly what it writes today plus the progress file.
5. `_verify_code_shas` stays strict (later stages run on the code that finished the stage).
Tests (tests/test_dataset_v0.py or a new file; tiny run with --kinds 2 kinds --allow-missing, small --train, workers 2):
fresh run == run killed after k cells + --resume, byte for byte (candidates.jsonl, canaries.jsonl, meta minus "resumed");
a resume refuses on changed args, changed kernel file, a truncated last cell is recomputed. Each test must fail on the
old code (mutation-check). Never touch out/dataset_v0 (a live run writes there): use tmp dirs.
Run: `CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 timeout 3000 nice -n 10 /home/arjun/polyzero/.venv/bin/python -m pytest -q <your tests>` (dataset tests are slow; run only yours plus test_dataset_v0 -k candidates if feasible).
Do not edit files listed in docs/m2/codec_freeze_v1.json. Never open targets/h1, targets/h2. No commits, no push.
Report: design, diff summary, test counts, mutation results, open questions.
