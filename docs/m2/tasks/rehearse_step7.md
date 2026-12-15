# Task rehearse_step7: one command that runs the whole step-7 chain (a practice run, never a result)

Goal: find every break in the chain before the real dataset exists, and measure how long each stage takes. Allowed by
advisor item 15 (training on wave data as a shakedown; the weights are deleted). It calls the existing scripts as
subprocesses; it changes none of them and copies none of their code.

`scripts/ops/rehearse_step7.py --out DIR --train N --preset nano15 --samples S --value-samples SV [--workers 8]
[--threads 4] [--device cuda|cpu] [--eval-limit 0] [--from STAGE] [--to STAGE] [--clean-weights]`

Stages, in order (each: one subprocess, its own log DIR/logs/STAGE.log, a row in DIR/stages.jsonl: command, exit code,
wall s, CPU s of the children, peak RSS, output bytes, start / end time, git commit):
1. `candidates`: build_dataset_v0.py candidates --train N --judge-raster native --allow-missing (kinds not written yet).
2. `final`: build_dataset_v0.py final (no drop files: contamination is not part of the practice run).
3. `precompute`: precompute_step7.py, splits train,val_a.
4. `train`: train_step7.py, bf16 on cuda (fp32 on cpu), with the dataset's canaries and their sha.
5. `eval_greedy`: eval_step7.py on seven and on val_a512, greedy.
6. `labels`: value_labels.py --dataset, splits train,val_a. 7. `value_pre`: value_precompute_step7.py.
8. `value_train`: train_value_step7.py on the policy's best.pt, with the canaries. If its output checkpoint holds only the
   value weights, say so in the report and use whatever the repo already has to load both; do not invent a format.
9. `eval_beam`: eval_step7.py --decoder beam on seven, value weight 0 and 1 (B 8, K 16).
10. `identity`: identity_9v.py --smoke --set seven, value weight 0 and 1. 11. `r6`: r6_gate.py, checkpoint against itself.
12. `summary`: DIR/summary.json + DIR/summary.md: the stage table; programs / positions / value rows; samples per second
    in training; the scale-up of every stage to 80,000 programs (linear in programs, said as an estimate); every count
    of errors, shortfalls, fallbacks; the metrics under the heading "practice run, never a result".
- Finished stages (exit 0 and their output present) are skipped on a re-run; `--from` runs again from a stage (it moves
  the old output aside as STAGE.old-N, deletes nothing).
- A stage that fails stops the chain with its last 30 log lines and a non-zero exit. No stage is retried silently.
- Only subprocesses of stages 4 and 8 may see the GPU; every other stage gets the three hide variables. All get
  PYTHONHASHSEED=0 and OMP_NUM_THREADS. Every stage has a timeout option with a sane default.
- `--clean-weights` (after summary): deletes the *.pt files under DIR, prints their sha256 and says so in the summary.
- Refuse: DIR under targets/, any held-out or test split in an eval. Never call stop_d.py (one look at the test split).
- The scripts that need a clean tree stay as they are. If a stage refuses in your dirty worktree, do not bypass it in
  the code: run your smoke on a CPU-only copy as far as it goes and list exactly which stages you could not run.

Smoke: `--train 90 --preset nano5 --samples 2000 --value-samples 1000 --device cpu --workers 4`, in out/ of your worktree.
If small data makes a stage impossible (for example an empty val_a split), raise N up to 400 rather than skip the stage.
A bug you find in an existing script: do not fix it; report file:line, the cause and a proposed fix.
Tests (tests/test_rehearse_step7.py, with fake stage commands, no real training): order; skip of finished stages; stop on
failure with the log tail; --from moves the old output aside; GPU visible only for the two training stages; refusal of
targets/; clean-weights deletes only *.pt under DIR (a symlink that leaves DIR is not followed).
Mutation checks: let a failed stage continue -> a test fails; show the GPU to an eval stage -> a test fails.
Check: /home/arjun/polyzero/.venv/bin/python -m pytest -q -W ignore tests/test_rehearse_step7.py tests/test_step7_isolation.py
(add the new script to the list in tests/test_step7_isolation.py).
