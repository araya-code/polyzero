# Review fix_gate_data (first review; Codex sol medium; read-only apart from mutations you undo)

Work only in the worktree ~/.t3/worktrees/polyzero-m2/t3-77f599e8-79b23dac5f784f2e (full path /home/arjun/.t3/worktrees/...). The spec is
docs/m2/tasks/fix_gate_data.md, the background docs/m2/step7_bughunt.md. `git diff` plus the untracked polyzero/model/inputs.py,
tests/test_inputs.py and tests/test_stop_d.py are the change. Never run stop_d.py on real data; never open targets/h1 or h2. No long
runs, no pytest of more than 10 minutes, at most 2 threads. The senior has read the code, and the tests pass.

1. Look for real faults only: a way to get a second look, a pass from a void run, a candidate accepted that the trainer or decoder would
   refuse (or the other way round), a check that runs after the thing it guards, a guard that can be skipped by an argument.
   Ask in particular: does `_check_frozen_codec` in build_dataset_v0.py use exactly the masks, widths and codec options the decoder and the
   trainer's samples.py use? Does load_weights in stop_d.py stop when policy weights are missing? Does `_MEASURES` ever mix two programs?
2. Mutation checks (the worker did not get to them). Break each guard once in the code, run only its test, undo: registration value compare,
   O_EXCL reservation, same-checkpoint refusal, rounding before the bar, bar_met null when void, stage check, width mask,
   RasterMismatch swallowed, shell filter, code-sha check in topup/final, split refusal in precompute. Name every mutation no test catches.
3. End with the worktree exactly as you found it (`git diff | sha256sum` before and after).

Report, at most 25 lines: ACCEPT or ACCEPT WITH FIXES or REJECT; each finding with file:line, how it fails and the smallest fix; the
mutation list with caught / not caught; the two checksums.
