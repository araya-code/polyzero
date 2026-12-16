# Task rehearse_step7 round 2: bring the practice-run script up to date with the merged trainers

Worktree W = `/home/arjun/.t3/worktrees/polyzero-m2/t3-a81c10e1-d76a9eefcdba227b` (branch t3/rehearse-step7; the first version is committed and wip/m2 is merged into it). Edit files
only there: `scripts/ops/rehearse_step7.py`, `tests/test_rehearse_step7.py`. Base spec: `docs/m2/tasks/rehearse_step7.md`. No commit, no push, no GPU, never stop_d.py, never
targets/h1 or h2. The existing scripts are not changed: a bug in one is reported with file:line, cause and proposed fix.

What changed on wip/m2 since the first version (read the argument parsers and the checks of each script the chain calls, compare with `_stage_commands`):
1. `train_step7.py` / `train_value_step7.py`: `--samples` must be a multiple of `--batch` (refuse early with a clear message, or round UP and say so in the summary);
   `best.pt` has `stage` and `usable`; only a run on val_a that passed its end canary check is usable; canaries need both directions and the manifest's sha; the value
   store may list `skipped` programs (show the count). Checkpoints can be resumed: say what `--from train` does with a half-finished run.
2. `build_dataset_v0.py`: completion record with digests, provenance of code files; `final` refuses a changed code file.
3. `precompute_step7.py`, `eval_step7.py`: split and manifest checks (`--manifest`, `--programs`).
4. `d55_value_weight.py` is not part of the chain; leave it out.
Also judge the script itself as a reviewer: 860 lines is a lot for a chain runner. Remove what no spec line asks for, keep behaviour and tests.
Every stage that needs a clean tree must be named in the summary; the real practice run happens in a detached clean worktree.

Check with the smallest chain you can run in under 15 minutes on 3 workers, CPU only: e.g. `--train 90 --preset nano5 --samples 2048 --value-samples 1024 --device cpu
--workers 3 --to final`, then argument checks of every later stage against the real parsers (a test that parses each generated command with the real script's parser, so that a
later change of an option breaks the test). The senior runs the full smoke. If the dirty tree stops a stage, say which and go on.
Tests: pytest tests/test_rehearse_step7.py tests/test_step7_isolation.py. Nothing of yours runs when you end.
Last message, at most 25 lines: what changed, lines before and after, bugs found in other scripts, test totals, the exact command for the full smoke.
