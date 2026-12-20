# Task: `scripts/gen_contamination.py --workers N` (exact speed-up, R2)

Why: one process renders ~0.2 s/program (pilot 20 Dec: 2,000 programs 394 s); the dataset candidates hold ~120k ok
programs -> ~7 h. Arjun runs the `--refs held` mode himself and must not wait 7 h.
Do:
1. Add `--workers N` (default 1 = today's code path, unchanged). With N > 1, `run()` renders the programs (the
   `ctx.item(generate(...))` loop) in a spawn Pool of N processes (OMP_NUM_THREADS=1 per worker), in chunks, keeping
   the original program order. Stage A and stage B stay in the parent (or are split exactly). Rendering of refs may
   stay serial. Every output (seen JSON, held --drop and --sealed files, printed lines except timings) must be
   BYTE-IDENTICAL for N=1 and N>1.
2. The held mode must still print only what it prints today (never a prop name, per-prop value or per-kind count).
3. Tests (new tests/test_contam_workers.py): seen mode on a small --gen set (2 kinds x 20 seeds) gives byte-identical
   --out for workers 1 vs 3; the same for `run()` results; the held path is tested with a temp folder of the 7 examples
   standing in as "held" refs (NEVER targets/h1 or targets/h2): --drop and --sealed byte-identical for 1 vs 3 workers.
   Each test must fail when the parallel path is broken (e.g. reorder chunks) - mutation-check and say so.
Rules: never open targets/h1, targets/h2; do not edit files in docs/m2/codec_freeze_v1.json; no new dependencies.
Run: `CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 timeout 1800 nice -n 10 /home/arjun/polyzero/.venv/bin/python -m pytest -q tests/test_contam_workers.py tests/test_gen_contamination*.py` (whichever exist). Max 4 processes.
Report: diff summary, tests, mutation results, measured speed (programs/s for 1 vs 4 workers). No commits, no push.
