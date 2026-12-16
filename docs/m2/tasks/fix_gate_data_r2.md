# Task: fix_gate_data round 2 (findings of the Codex review, all accepted by Opus, 16 Dec)

Work ONLY in the worktree `/home/arjun/.t3/worktrees/polyzero-m2/t3-77f599e8-79b23dac5f784f2e` (branch t3/fix-gate-data, changes uncommitted: keep them).
Base spec: `docs/m2/tasks/fix_gate_data.md`. Background: `docs/m2/step7_bughunt.md`. No commit, no push, no STOP D run, no real dataset build.
Never open `targets/h1` or `targets/h2`. Do not change a bar, a metric or a pre-registered rule. Smallest change that closes each finding.

## scripts/stop_d.py
1. **Scan + reserve is one step.** Hold an exclusive `fcntl.flock` on a lock file in the git COMMON directory (all worktrees share it) around the scan
   for an earlier look of the same checkpoint and the writing of the reservation. Keep `O_EXCL` on the look file.
2. **`--smoke` never scores exam data.** Smoke accepts only rows whose kind is a train kind AND whose seed is a train seed, worked out from the split
   rule itself, never from the split label in the input. No generated `held_out` or `test` rows in smoke.
3. **Registration = HEAD.** Compare the bytes of the working registration file with the blob at HEAD (`git show HEAD:path`), refuse a difference, and parse those
   verified bytes (an assume-unchanged file hides from `git status`).
4. **Setup failures after the reservation** (missing weights, bad regeneration, any exception before the first decode) end as `void_before_decode`, never as a
   look left `reserved`. A failure after the first decode keeps today's rule.
5. The regeneration check hashes **every** manifest row before scoring, not only `test` and `held_out`.

## scripts/build_dataset_v0.py
6. **Stop at the first RasterMismatch:** take results as they arrive (`imap_unordered` or equal), terminate the pool on the first mismatch, put successful
   batches back in seed order. Output bytes for a good run stay exactly the same as now (test: same bytes with 1 and 3 workers).
7. **Completion record:** a candidate build removes the old record first, and writes a new one LAST (temporary file + `os.replace`) with the SHA-256 of the
   candidate file(s) and the canary file. `topup` and `final` refuse when the record is missing or a digest differs.
8. Add `samples.py` to the provenance code hash list. Look for any other module whose code decides the dataset's bytes or its width check and is missing too.

## polyzero/model/inputs.py
9. Resolve and guard **each file** before opening it (child symlinks such as `precompute_meta.json`, `meta.json`, `index.jsonl`), not only the store directory.

## Tests (each must fail when its fix is taken out; check that by hand and say so per test)
- 1: a second process holding the lock blocks the scan; two processes with different look ids and one checkpoint -> exactly one reservation.
- 1b: plant the look file between the scan and the open -> refusal (removing `O_EXCL` must fail this test; today nothing catches it).
- 2, 3 (with `git update-index --assume-unchanged` in a temporary repo), 4, 5, 6, 7 (interrupted rebuild beside old valid metadata), 9 (child symlink).
- Use temporary directories and temporary git repos; never the real common directory or the real look folder.

Run, GPU hidden, OMP_NUM_THREADS=2, timeout 1200: tests/test_inputs.py test_stop_d.py test_dataset_v0.py test_d55_value_weight.py test_identity_9v.py.
Read only what you need (the two scripts, inputs.py, their tests). The PC is busy: no job over 20 minutes, nothing left running when you end.

Last message, at most 25 lines: per finding what changed (file:line), which test catches it and that the mutation was seen to fail; test totals; open points.
