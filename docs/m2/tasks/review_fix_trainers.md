# Review: fix_trainers (read-only review; another provider's code)

Worktree W = `/home/arjun/.t3/worktrees/polyzero-m2/t3-4186263e-90e86ad0970544d5` (uncommitted diff on its base). Spec: `docs/m2/tasks/fix_trainers.md`, background
`docs/m2/step7_bughunt.md`. Files: scripts/train_step7.py, scripts/train_value_step7.py, polyzero/model/ckpt.py, tests/test_train_step7.py
(polyzero/model/inputs.py and tests/test_inputs.py are copies from another task: do not review them).
Never open targets/h1 or h2. Change nothing in W; experiments go in a copy under /tmp with your own name, deleted at the end.

Try to prove it WRONG. Check at least:
1. Stream: every position used exactly once per epoch across batch borders; same order for any resume point; exact count of samples used.
2. Resume: is EVERYTHING that shapes the next step restored (model, optimiser, scheduler, stream cursor, torch/numpy/python RNG, EMA or best-metric state, counters, GradScaler
   if any, value trainer's frozen policy)? What differs on GPU with autocast? Prefetch threads or workers that run ahead of the saved cursor?
3. Checkpoint publication: kill the process between each pair of steps in thought (temp write, fsync, replace of best, replace of last): does resume always
   end in a right state, never in a wrong `best`?
4. Canary rule: can best.pt ever look usable before its check passed, or after a miss? Synchronous checks: cost per run at the real cadence?
5. Subset rule: nested for every pair N1 < N2; equal shares; ties; independent of the order of the input.
6. Spearman with ties against scipy or a hand computation; null can never win; value_q is the only parameter whose decay changed.
7. Speed: did the training step, the batch building or validation get slower (compare old and new on one small CPU run, same thread count)?
8. Old command lines of scripts/ops/rehearse_step7.py (worktree t3-a81c10e1-d76a9eefcdba227b) still work with the new argument checks.

Last message, at most 25 lines: ACCEPT or REJECT first; then findings ranked by severity with file:line, the failing scenario and the smallest fix; then what you
ran. No praise, no list of things that are fine beyond one line.
