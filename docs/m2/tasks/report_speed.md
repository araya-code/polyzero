# Task report_speed: the 200-seed generator report at least twice as fast, with the same rows

**Why.** One report (`python -m polyzero.gen.report --kinds K`) is 600 to 1,200 programs and takes 1 to 3 hours on 4 workers (about 11 s per
program and core). Every new kind needs one, and the training data (about 90,000 programs) goes through the same Judge code.
This is now the slowest part of the whole project.

**Measured (Opus, 16 Dec, rocket medium/varied, cProfile, cumulative):** evaluate 21.7 s for 2 programs; `judge.checks.check` 17.1 (called twice per program: as
built, and after the codec round trip); in it `hidden.measure` 16.7: `visible_points` 6.9, `raster.rasterise` 6.8 (torch path), `_winding` 6.1,
`_distances` 2.4; `kernel.build` 3.7; `encode` 2.0; `generate` 1.1. Profile again yourself on 4 kinds of different families first.
The round trip mostly gives the same parts in another ORDER, sometimes with changes in the last bits, so "skip the second check when equal"
helps only a few kinds.

**Build (in this order of value; stop when a step gives under 5 %):**
1. `judge/hidden.py`: faster paths for `_winding`, `_distances`, `visible_points` and what `measure` calls around them. Free choice: Rust in
   `native/src` (the pattern of raster.rs + polyzero/native.py: ABI number, source hash, reasons), fewer points or triangles where the result provably
   cannot change, no repeated work inside one call. No new dependency.
2. `gen/report.py`: option `--judge-raster {torch,native}`, default torch, with the cross-check rule of scripts/build_dataset_v0.py (`evaluate`,
   `xcheck_by_job`, `near_limit`, `_both`): reuse that code (move it to one shared module, one implementation), do not copy it. raster.py `_caller_ok`
   may also accept `polyzero.gen.report` run as `__main__` (Opus ruling, 16 Dec, DECISIONS D56). report.json `meta` records the backend, native provenance
   and cross-check counts. A report with a mismatch is void: exit non-zero.
3. `kernel.build` in the report through the existing exact native kernel (polyzero/native.py `Arm`), only if its rules allow it here.

**Exactness (hard, R2).** The old numpy path stays, is the default for every caller that is not named here, and is the reference. A fast path must give:
the same list of failures and **the same bytes in every value `hidden.measure` returns**. Where a fast formula can differ in the last bits (arctan2,
summation order), use it only to decide clear cases and recompute with the old code inside a proven error band around each threshold; a returned value is
always the old code's value or proven equal to it. Nothing in the Judge's limits, sampling, seeds or order changes. No fast-math flags.
The switch is explicit (as raster's `set_backend`), never silent; a stale or missing library refuses with the reason.
STOP gates, the search, d55, held-out scripts stay on the old path: do not touch them.

**Tests:** (a) `measure` old against fast on 3 seeds of every registered kind, all budgets, varied and hard: equal bytes; (b) random and nasty inputs: points on faces,
edges and vertices, degenerate triangles, coincident shells, a point near each threshold; (c) whole report rows (without the timing fields) old against fast on 2 kinds,
10 seeds; (d) a mutation (one changed sign or a removed error band) makes (a) or (b) fail; (e) refusal of other callers and of a stale library;
(f) existing test_native, test_raster_*, test_dataset_v0, test_gen_report_merge and the hidden/legality tests stay green.

**Limits:** files: polyzero/judge/hidden.py, polyzero/render/raster.py (`_caller_ok` only), polyzero/gen/report.py, polyzero/native.py, native/src/*, scripts/build_dataset_v0.py (only
the move of the cross-check code; same rows), one new shared module, tests. The PC is full: at most 2 processes of yours at a time, OMP_NUM_THREADS=1, GPU hidden.
Build Rust inside your worktree only. Never open, list or search targets/h1, targets/h2. No git commit, merge or push; no new dependency.

**Report (at most 30 lines):** seconds per program old and new for 4 kinds (interleaved, one thread, with the load), split by step; the proof of the error band in
short; what you left out and why; files; the pytest lines; anything unsure.
