# Step-7 change 7: p48 regression report (pre-registered 15 Dec, before the run)

Advisor review 15 Dec, change 7; D52 STOP C re-measure "Regression rule". Report only (R14).

**Run:** `scripts/ops/p48_regression.sh` (alone, load < 1 before the run, else VOID; GPU hidden; CPU-4), one run,
`out/step7/p48_regression/`. Same leaf as STOP C's chosen row: `out/stopc2/leaf_masked.json` (scalar arm masked build
+ arm op_wmax, ms/child from the STOP C run), Rust raster keys, leaf render v2, views 4, grid 4, beam 8, K 16, shared
LeafHead, fp32, parts 48, well + watchtower. Both architectures timed in the same process.

**Changed flags vs the STOP C row (old = PolyBrain, v1 = BrainV1):**
- (a) real part features (`polyzero.model.part_features`, numpy, the example's largest part) + PartEncoder per child
  (STOP C: a stub encoder on random input);
- (b) the open-part GRU step (token embedding + GRUCell) per child (new);
- (c) committed-only canvas (step-8 leaf rule): leaf render, rgb diff and canvas CNN only for children that commit a
  part (POSE), at the sibling harness's position-class mix (well 192/540, watchtower 128/505); others reuse the parent's
  canvas tokens;
- (d) LeafHead memory + 1 token (the open-part token), cond 3 tokens (STOP C: 4);
- (e) trunk per expansion = BrainV1 forward at batch 8 + the full conditional head pass (token head + all field heads
  of the table: an upper bound on one expansion's policy).

**Rule (advisor):** worse-model nano15 v1 < 328 valued/s → advisor before any training; the trunk is never re-chosen
silently. The same-process old row is reported next to it (STOP C: 358.1).

**Found before the run (smoke, not a measurement):** part_features as first written triangulated every face (fan, in
Python): 84 ms (well) to 463 ms (watchtower) per part. Replaced by Newell area / volume / sum(n−2) triangles
(vectorised by face size), equal to the triangulated reference to 1e-16 on the 7 (test kept): 0.25 / 0.63 ms.

## Result (19 Dec 16:33 IST, one run, load 0.08 before, commit 5a4f1c7)
Worse model nano15 v1: well 542.0/s, watchtower **333.9/s ≥ 328: no advisor trigger.** v1 is 2-9 % slower than old per row
(features 0.17-0.49 ms, GRU ~0.1 ms, trunk +0.4 ms per expansion). Raw: docs/m2/step7/p48_regression_run.log and .jsonl.
