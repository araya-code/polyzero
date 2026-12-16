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

## Start note (Opus, 16 Dec 06:10): runs beside fix_gate_data round 2
- `polyzero/model/inputs.py` is not merged yet. Before you start, copy it with its test from
  `/home/arjun/.t3/worktrees/polyzero-m2/t3-77f599e8-79b23dac5f784f2e` (polyzero/model/inputs.py, tests/test_inputs.py) into your worktree, use its public functions and
  do NOT edit it (another worker owns it; only its file-opening internals may still change). If you need another function there, put it in ckpt.py and say so.
- Your files: scripts/train_step7.py, scripts/train_value_step7.py, polyzero/model/ckpt.py, their tests. No other file.
- Resume test (2) must stop at three kinds of points: inside an epoch, at an epoch border, right after a validation. Also with the canary rule (7) on.
- Put shared code (stream, checkpoint write/read, resume checks, subset rule) in ckpt.py once; both trainers use it. Keep it small.
- No real training and no GPU; tests use tiny synthetic stores. No job over 20 minutes; OMP_NUM_THREADS=2; nothing left running when you end.
- Last message, at most 30 lines: per item file:line, the test and that it failed on the old code, the one-step equal-bytes proof, test totals, open points.

## Ruling on item 7 (Opus, FINAL, 16 Dec 06:20): no blocking canary per checkpoint
The first version checks all canaries, blocking, at every new best (up to 50 times). 128 canaries on the torch Judge cost minutes each time: hours of idle GPU that
also eat the 12 h box, so a run could end by the clock instead of by S. The canaries test Judge + kernel + generators + codec, never the weights: a check covers
every checkpoint written since the one before. So:
- Blocking check at launch and resume, and at the end. Between them one background check at a time, started at the timed checkpoint (30 min) as in the old code; its
  verdict is collected at the next eval or timed checkpoint. A miss stops the run (exit 4) and the child process never outlives the trainer.
- `best.pt` is written with `usable: false` during the run. Only after the end check passed does a real run publish the same weights with `usable: true` (atomic, `last.pt`
  holds the new sha, crash-safe like any other best). A miss, crash or stop leaves it unusable. The value trainer, eval_step7, precompute and STOP D refuse an unusable policy
  in a real run (trainer side here; the other scripts in a follow-up if they are not covered).
- The box clock does not count blocking checks (launch, end). Resume bit-equality must hold with background checks on.
Tests: number of checks for a run with several new bests; best unusable before the end check and after a miss; crash between end check and publication, then resume.

## Round 2 (Opus, 16 Dec): two changes, then done. Gemini accepted the rest; Opus read all of it and agrees.
A. The canary ruling above.
B. `validate_inputs` refuses a value store that lacks a val-A program, but value_precompute_step7.py drops a program without valid siblings, so one such program would
   block every real value run. `value_precompute_step7.py` writes `skipped: {id: {split, reason}}` into value_meta.json; the trainer accepts a missing val-A program only when
   it is listed there, refuses any unlisted one, refuses when more than 1 % of val-A is skipped, and logs the number in the start event. Tests for the three cases.
Nothing else changes; the one-step equal-bytes proof and the resume tests must still pass. Last message at most 15 lines.
