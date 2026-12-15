# Task fix_trainers: both step-7 trainers resume exactly and use every sample (start after fix_gate_data is merged)

Read docs/m2/step7_bughunt.md first. Files: scripts/train_step7.py, train_value_step7.py, a new polyzero/model/ckpt.py, tests.

1. **Sampler (20).** One endless stream of positions: a seeded permutation per epoch, the tail carried into the next epoch. Works with fewer
   positions than one batch. S must be a multiple of the batch (else refuse); the count of samples used is exact and reported.
2. **Resume (10).** The checkpoint holds model, optimiser, scheduler, epoch and cursor of the stream, all RNG states. Resume refuses when arguments, train
   ids, store meta or code sha differ. Test: a run stopped at any step and resumed = the uninterrupted run, bit for bit on CPU, for both trainers.
3. **Checkpoints (11).** Write to a temporary file in the same folder, fsync, os.replace. `last` records step and sha256 of `best`. `--resume` with an
   output folder that has files but no `last` refuses. The value trainer gets the same.
4. **Validation (12).** Refuse an empty or incomplete val-A split (ids against the manifest, polyzero/model/inputs.py) and a non-finite metric. Selection in fp32.
5. **Scaling subsets (13).** For --train-limit: in each cell (kind, budget, preset) rank programs by sha256 of their id; sort all by (rank + 0.5) / cell size, then by the
   hash; take the first N. So subsets are nested and every cell keeps its share. Record the ids sha and the count per kind.
6. **Stage (14).** Checkpoints carry `stage` "policy" / "value" and the sha of the policy checkpoint for the latter.
7. **Canaries (17).** A real run needs both directions, bound to the manifest's canary sha; best.pt is not marked usable until the check of its step
   passed. A miss stops the run.
8. **Value metrics (21).** Spearman with average ranks; zero variance gives null, never +-1, and cannot win selection. value_q gets no weight decay.

Each item: a test that fails on the old code. Training maths does not change otherwise: prove it with one step from the same
batch, old and new code, equal bytes. Keep existing command lines working (scripts/ops/rehearse_step7.py calls them).
