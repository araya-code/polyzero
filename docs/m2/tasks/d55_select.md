# Task d55_select: the script that applies DECISIONS D55 (beam value weight)

Read the D55 row in docs/DECISIONS.md first. It is pre-registered: the script implements it exactly and has no option that
changes the grid, the blocks, the bootstrap or the rule.

`scripts/d55_value_weight.py --ckpt C --store STORE --out DIR [--workers 4] [--threads 4] [--identity SUMMARY.json] [--smoke N]`
1. Programs: `eval_step7.val_a512` order; block 1 = 0-191, block 2 = 192-383. Scoring: `eval_step7.beam_score` (B 8, K 16,
   scalar, value_weight w). Reuse both, copy nothing.
2. `--workers` processes, each with `--threads` torch threads (default 4, the number D55 names) and the GPU hidden. A row
   must not depend on the worker count or on the order (test). Rows go to DIR/rows.jsonl as they finish (block, w, name,
   eval row, ckpt sha); a restart with the same inputs continues, with another sha, git commit or setting it refuses.
3. Cost guard: the first 16 programs of block 1, all four w, give seconds per program (sum of each row's `seconds` / number
   of workers); the prediction for both parts > 12 h -> both blocks use their first half. The decision and its numbers
   are written to DIR/guard.json before any IoU is read by the code that decides; it uses seconds only.
4. Select on block 1 (w > 0 with the highest mean iou; tie -> smaller w). Write DIR/select.json. Then confirm on block 2:
   only w* and 0, paired by program, 10,000 bootstrap resamples (numpy default_rng(0)), the 2.5 % / 97.5 % percentiles of
   the mean difference. Verdict: `W=<w*>` if the lower bound > 0, else `W=0`. A missing or double row -> error, no verdict.
5. DIR/summary.json: verdict, both parts' numbers, per family and per budget means, seconds per program, leaves valued,
   zero reasons, provenance (ckpt sha, git, config, scripts' shas). Print one JSON line.
6. Refuses without --smoke: a dirty tree; a checkpoint without value weights; no --identity file, or one whose verdict is
   not PASS, whose ckpt_sha256 differs, or whose value_weight is not 0; a store with fewer than 384 val-A programs.
   `--smoke N` uses blocks of N programs and prefixes the verdict SMOKE.
7. Never val-B, the test split, the 45, H1 or H2. Add the script to the list in tests/test_step7_isolation.py.

Tests (tests/test_d55_value_weight.py, scoring replaced by a stub table): selection and tie; the confirm uses block 2 only
(planted: w* wins block 1 and loses block 2 -> W=0); bootstrap bound equals a value computed in the test; guard from
seconds only (change all ious -> same guard); resume continues without a second scoring; each refusal; 1 worker = 3 workers.
Mutation checks: confirm on block 1 -> a test fails; `>=` in place of `>` at a bound of exactly 0 -> a test fails.
Smoke: `--smoke 2` on a throwaway checkpoint with random value weights over out/step7/smoke/run1/best.pt (say so), with the
store /home/arjun/polyzero-m2/out/step7/smoke/pre (read-only); if it has no val_a rows, say so and test with the stub only.
Check: /home/arjun/polyzero/.venv/bin/python -m pytest -q -W ignore tests/test_d55_value_weight.py tests/test_step7_isolation.py
