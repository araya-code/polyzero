# Task legality_d59a: decoder legality amendment D59a (critical, frozen code)
Read docs/m2/advice/20261223_2215_legality_gap.md (FINAL; implement it EXACTLY: scope, tests T1-T4, the seven mutations, suites,
smoke, end-to-end) and docs/DECISIONS.md rows D59 and D59a. Question + evidence: docs/m2/advice/q_legality_gap.md,
docs/m2/step7/rehearsal_d58a.md (policy_full section).
Files: polyzero/model/legality.py, polyzero/model/samples.py, polyzero/model/actions.py (rule C, Q.lin only), the check_tokens caller(s),
polyzero/model/decode_v1.py (mask_fn_for offset branch + decoder-only residual caps), docs/m2/codec_freeze_v1.json (new sha256 for
legality.py, samples.py, actions.py), new tests (tests/test_legality_d59a.py). Do NOT touch fields yaml, default.yaml, width_mask.py, normal_form.py.
Rule C is kept only if the pre-check recount on out/rehearsal_d60b/release (all programs + canaries.jsonl, new code vs 8a39b60) shows:
check_tokens 0 hits on tokens and dec_tokens; token diffs only translate (1023,+0.5)->(1024,-0.5); canonical decode identical. Otherwise
revert C and report. Write the recount as a script (scripts/check_d59a_gate.py <programs.jsonl> <canaries.jsonl>, prints counts only) so the
senior can run the same gate on the real final later.
NEVER open targets/h1, targets/h2, out/sealed, out/contam_v0/held_*, out/dataset_v0; never run tests/test_h1.py / tests/test_h2.py.
CPU only, GPU hidden: CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 timeout 1200 /home/arjun/polyzero/.venv/bin/python -m pytest -q ...
Heavy runs (smoke precompute + 200 steps, greedy eval on val_a512 with out/rehearsal_step7/policy_full/best.pt, the recount) under
`systemd-run --user --scope -p MemoryMax=24G` and one at a time; the greedy eval may use --device cpu. Rehearsal folders are read-only
(write new outputs under out/d59a_check/). Mutation-check each new test (each must fail on 8a39b60). Commit on your branch; never push.
Report <= 30 lines: diff summary, tests + suites, each mutation and the test that caught it, recount numbers, smoke result, greedy `ir:` count.
