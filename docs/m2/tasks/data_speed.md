# Task data_speed: faster dataset candidates and value labels, exactly the same output (D57)

Why: the step-7 practice run (300 train programs, busy PC) needed 5195 CPU-s for `candidates` and 4414 CPU-s for `value_labels.py` (320 programs, 5840 rows).
Scaled to 80,000 programs each step takes days. Every saved second here is a day of the project.

Read: docs/DECISIONS.md D52, D56, D57; polyzero/gen/judge_fast.py; scripts/build_dataset_v0.py; scripts/value_labels.py; polyzero/judge/soft.py;
docs/m2/step6/dataset_throughput.md; tests/test_report_speed.py (how equality is proven).

## Part A: candidates
1. Option `--judge-hidden {numpy,native}` (default numpy) for `candidates`, refused without `--judge-raster native`. The caller guard in judge_fast must allow
   exactly two main scripts: polyzero/gen/report.py and scripts/build_dataset_v0.py (also in their spawned workers), nobody else.
2. The cross-check of D57 is what judge_fast.evaluate already does with compare_geometry; check that canary jobs and the near-limit rule go through it.
3. candidates_meta.json and manifest.json record judge_hidden. scripts/ops/rehearse_step7.py passes the option on.

## Part B: value labels
1. Profile first: where do the CPU seconds of one label row go (masks, build, rasterise, score, encoding, canary replay, process start)? Put the table in your report.
2. Remove repeated work inside one program first: the target, prefix state, masks, parts and renders that rows of the same program share.
   After that, use existing exact native paths only if the decision register allows them for labels; if you need a new allowance, write the question, do not take it.
3. The label file must stay byte-identical (same rows, order, floats), whatever the worker count. Old path kept behind an option (R2).

## Limits
- polyzero/judge/*.py is frozen (tests/test_judge_version.py must pass). No change to what a label means, to sampling, limits, splits or seeds. No new dependency.
- Do not run `final`, STOP gates or anything on held-out data. Never open targets/h1, targets/h2.
- The PC is busy: at most 3 processes, GPU hidden, every command with a timeout. Compare old and new side by side (interleaved), in CPU-seconds, not wall time.

## Proof
- A: candidate rows byte-identical (old options vs new) for at least 4 kinds x 3 presets x 4 seeds, plus a small `candidates` run both ways with identical candidates.jsonl
  and canaries.jsonl. A test that a changed hidden measure voids the run, and that the new option is refused alone and from another main script.
- B: label files byte-identical (sha256) on at least 12 programs of 6 kinds, old vs new, with 1 and 3 workers. A test that guards each reuse (it must fail when the reuse is wrong).
- pytest: tests/test_judge_version.py test_report_speed.py test_dataset_v0.py test_canary_corrupt.py test_rehearse_step7.py and the value-label tests.
- Report at most 25 lines: CPU-s per candidate and per label row before and after, the profile table, what is left and what it would take.
