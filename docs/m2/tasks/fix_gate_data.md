# Task fix_gate_data: STOP D, dataset build and input guards must be strict

Read docs/m2/step7_bughunt.md first. Files: scripts/stop_d.py, eval_step7.py, build_dataset_v0.py, precompute_step7.py, a new
polyzero/model/inputs.py, tests. Never run stop_d.py on real data; tests use synthetic files. Never change a bar or the Judge.

1. **STOP D registration (1, 2, 3).** A real run needs `--registration FILE`, committed in git and unchanged: look id, sha256 of checkpoint,
   programs, manifest, canaries and codec table, preset nano15, threads 4, expected counts of test and held_out. Every value is compared
   before anything else. Then the look is reserved: `<git common dir>/polyzero_looks/<look id>.json`, created with O_EXCL (shared by all
   worktrees), status `reserved`. Then ALL programs are regenerated and checked (hash, unique ids, exact id set and count of the
   manifest) before the first decode; a fault -> status `void_before_decode`, exit. A used look id is never accepted again, whatever
   its status; also refuse when another look id was used with the same checkpoint sha. LOOKS.jsonl stays as a log.
2. **Verdict (19).** Full precision until after the comparison with the bar (also eval_step7's row IoU; rounding only for display).
   `bar_met` is null for smoke, a canary miss or any void run. Final status goes into the look file.
3. **Value head (14).** Checkpoints carry `stage`: "policy" or "value" (the trainer task writes it). eval_step7 and other decoders refuse
   a value weight > 0 unless stage == "value". A missing stage counts as "policy".
4. **Frozen codec (6).** The candidate check uses the frozen table codec (fields.table / codec_options, the one the trainer uses): encode, decode,
   every token legal under the decoder's masks (rule-B widths too), build, gates. Reasons are counted separately. candidates_meta.json records the sha of the
   codec table and of all code files `final` lists; `topup` and `final` refuse when one differs now.
5. **RasterMismatch (7)** stops the build at once, also from a worker process and from topup, with the job named (D52 9(i)).
6. **Shell filter (8), D49(2):** a program whose Judge-v1 shell share is > .90 is rejected with reason `shell_filter` (use the Judge's own
   measure). Report the rate per cell; list cells above 5 % as flagged in the meta and the manifest.
7. **Guards (18).** inputs.py: resolve the path (symlinks too), refuse targets/h1 and targets/h2; a function that checks a store against its
   manifest (sha, split membership of every id). Trainers and evaluators will call it; use it in the scripts of this task. precompute refuses
   the splits `test` and `held_out` without exception.

Each item: a test that fails on the old code. Keep existing command lines working (scripts/ops/rehearse_step7.py calls them); smoke modes
stay. Report per item: what changed, the test, and the candidate yield on 4 pilot kinds, seeds 0-19, before and after.
Check: the hidden-GPU pytest of AGENTS.md on every test file that imports a changed module.
