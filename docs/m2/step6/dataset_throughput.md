# Dataset v0 throughput (15 Dec ~09:20): the Judge's hidden-geometry raster dominates

## Measurement
- `build_dataset_v0.evaluate` runs 3 full Judge checks per program (generated, width NF, codec decode).
- Profile: ~75 % of the time is `render.raster.rasterise` (torch CPU, 512 px, hidden views); next is
  `judge.hidden._distances`.
- 24 programs (4 pilot kinds x 3 presets x 2 seeds), CPU, 1 thread, box shared with 2 writers:
  - torch raster (the reference): **6.85 s/eval**;
  - native raster prototype (`docs/m2/step6/native_judge_proto.py`, `polyzero.native.raster_keys`, the key buffer
    already proven byte-equal for the leaf raster, D52 O2 keys kept): **2.41 s/eval (2.8x)**;
  - rows identical (ok, reasons, NF hashes); raw depth/id buffers `torch.equal` on 12/12 hidden-view renders.
- NF and codec decode only rename/reorder parts (0/60 programs object-equal), so skipping checks 2-3 is not exact.

## Scale at 80k (store 88.9k, --over 1.3, plain probe now reused: commit 08e7307)
- about 125k evaluations.
- torch: ~860k CPU-s -> ~59 h at 4 workers.
- native: ~300k CPU-s -> ~21 h at 4 workers, ~10.5 h at 8.

## Conflict
D52 9(i) / polyzero/native.py: "the judge, dataset records and final outputs never use this module". The native Judge
raster needs a ruling before any use.

## Questions for the advisor
1. Allow a native raster path for dataset-v0 candidate checks? Proposed guards: opt-in switch (default = torch path,
   unchanged); refuse if the native library is stale/absent; a test of byte identity of rasterise() on the examples,
   random soups (test_raster_native edge cases) and generated programs; a runtime cross-check (every 50th program
   re-checked on the torch path inside the builder, any difference aborts); `judge_raster` recorded in the manifest.
   The final M2 gate and every reference score keep the torch path.
2. Workers for the candidates stage: 4 (rule 8) or 8 when no timing run and no writer is running?
3. Keep --over 1.3, or a deterministic top-up after contamination (same final set, ~25 % fewer evaluations, but the
   held contamination would have to be run twice by Arjun)?

## Advisor ruling (xhigh, 15 Dec ~09:50)
**Verdict: APPROVE WITH CHANGES.** The native raster is allowed for the dataset-v0 `candidates` checks only, under
the amendment below. Two exact fixes come first: they cost no amendment and roughly halve the work.

Read only: this note, the prototype, scripts/build_dataset_v0.py (evaluate, stream, candidates, final),
polyzero/render/raster.py, polyzero/native.py, tests/test_raster_native.py, judge/hidden.py, D52 9(i) +
advisor_d52_review item 9, and o2_log 3a.

### 0. New finding, exact: `stream()` evaluates about 2x the rows it keeps
- The first chunk is `n = max(64, deficit * 2)`, and every row past the last needed seed is discarded.
- A simulation of `stream()` with a fake pool (yield 98 %) gave:

| quota | evaluated / wanted |
|---|---|
| 10 | 3.85 |
| 40 | 2.00 |
| 325 | 2.00 |
| 600 | 2.00 |

- The note's "~125k evaluations" counts kept rows, so the real count is about 250k: ~118 h with torch at 4 workers.
- **Fix:** `n = min(cap_left, max(8 * workers, ceil(deficit / yield_so_far) + workers))`, with yield_so_far starting
  at 0.95.
  - The output is defined by seed order and trimmed to the last needed seed, so it is identical by construction.
  - Extend the existing stream test: chunk policies {old, new, n=1} give byte-identical candidate rows.

### Q1. Native raster for the candidate checks: YES, under conditions
- **Why it is acceptable:**
  - The raster's result is the per-pixel minimum over (quantised depth, triangle id) keys, which does not depend on
    order. So equivalence reduces to the per-(pixel, triangle) f32 arithmetic.
  - That arithmetic is byte-proven: 43,742 soups (o2_log 3a) and 12/12 Judge renders.
  - Depth is decoded from the keys by the same torch code on both paths.
  - D52 9(i) exists to keep the verifier exact (R4). A byte-identical backend keeps it exact (R2).
- **Guards missing from the proposal:**
  1. One switch inside `render.raster.rasterise` (an explicit backend argument or context), not the prototype's
     monkeypatch of `hidden.rasterise`, so every raster call inside evaluate() goes the same way.
     - Every other caller refuses the native backend, with a test. Callers: judge rescoring, m1_gate, refine finals,
       ref_build, NF/trace, h2 readiness, gen report, contamination, step-7 labels, STOP D, the M2 gate.
  2. Equivalence proven before the run, at the Judge's own settings:
     - hidden res 512 with `views_for` (including the low orbit), and the soft rig at 128;
     - on the 7, the 45, and every merged kind (≥ 20 seeds per budget x preset);
     - plus the test_raster_native edge cases rerun at 512: full-res bucket triangles, chunk boundaries, area ≈
       edge_eps, off-screen triangles;
     - pass = raw depth + id buffers torch.equal, 0 mismatches; evidence with provenance.
  3. Runtime cross-check, deterministic by job, not by worker order. Re-run on torch:
     - every job with sha256(kind, budget, preset, seed) mod 32 == 0;
     - every canary;
     - every passing row whose hidden measure (`hidden.measure`) is within 10 % of a v1 limit.

     Compare rows **and** raw buffers. Any difference: abort, mark the run VOID, never use its rows.
  4. A stale or refused library aborts the run; there is no silent fallback mid-run.
  5. Provenance in candidates_meta and the manifest: `judge_raster`, lib sha256, src hash, ABI, rustc version, and
     the cross-check counts.
  6. pytest passes with POLYZERO_NATIVE=0 and =1 (9(ii)).
- **DECISIONS amendment to D52 9(i)** (commit before the run):

  "9(i) exception (15 Dec): `native.raster_keys` may replace the torch key loop inside `render.raster.rasterise` for
  the build_dataset_v0 `candidates` gate checks only. Opt-in, torch by default. Byte equivalence is proven at the
  Judge's settings before use. A deterministic torch cross-check covers jobs (1/32), canaries and near-limit rows;
  any difference voids the run. Library pinned and recorded. Every other judge use, every reference score and the M2
  gate keep torch. Any other use needs its own ruling."

### Q2. Workers
- **8** when no writer and no timing run is active.
- **4** while one writer runs.
- **0** (do not start, or pause between cells) while two writers run, and during any timing or spike run: those run
  alone.
- Set `torch.set_num_threads(1)` and OMP_NUM_THREADS=1 per worker in `_init`.
- Test: 1 vs 2 workers give identical candidates.jsonl.

### Q3. Headroom
**Keep --over 1.3 with a single held-contamination run.**
- After the fixes, the 30 % headroom costs about 2 h of CPU. A second held round costs Arjun's time and up to a day
  of latency.
- Pre-registered fallback, only for cells that end short: a deterministic top-up.
  - It continues the same seed streams, within the same 5 x quota cap.
  - Contamination runs on the top-up rows only.
  - Arjun's second held run happens only then.
- Test: top-up and one long stream give the same final set on a fixture.

### Q4. Canaries
**Confirmed:** exclude every candidate row, in train, val, test and held-out alike, whose NF hash equals a canary's.
Count it as reason `canary_hash` (R13), with a test. Also:
- give known-bad canaries their raw canonical hash and exclude those matches too;
- dedupe the canaries among themselves;
- spread the known-good canaries round-robin over budgets and presets (today: varied preset, first budget only);
- spread the known-bad canaries round-robin over failure codes;
- evaluate canary verdicts on torch; in a native run, on both paths, and a mismatch aborts.

**Expected wall time** with all of the above: about 9-10 h at 8 workers native, or about 26 h torch-only.
