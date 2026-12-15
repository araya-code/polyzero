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
