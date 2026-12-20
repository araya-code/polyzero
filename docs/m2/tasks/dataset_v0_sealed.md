# Task: sealed held-drop driver (D60)

Spec = the advisor's FINAL ruling docs/m2/advice/20261220_2250_held_drops_leak.md: implement exactly its Task list items 3 and 4,
the "Driver spec" section (command line, S0 refusals, stages, loop, checks I1.., release folder, agent-safe manifest, the print
allowlist, error handling with tracebacks only in sealed logs) and the "Verification" tests (point 1: stub pinned/contamination
scripts). Files: NEW scripts/dataset_v0_sealed.py, NEW tests/test_dataset_v0_sealed.py, and the two-pass test added to
tests/test_dataset_v0.py. Read docs/m2/step6/pre_held_state.json for the real state format.
Hard rules: do NOT edit scripts/build_dataset_v0.py or scripts/gen_contamination.py (they are in _code_shas). Never open
targets/h1, targets/h2, out/sealed, or any out/contam_v0/held_* file; tests use temporary folders and fake "held" refs built
from public data only. Never run the driver on the real data. No new dependencies. Max 4 CPU processes.
Run: `CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 timeout 2400 nice -n 10 /home/arjun/polyzero/.venv/bin/python -m pytest -q tests/test_dataset_v0_sealed.py tests/test_dataset_v0.py -k "sealed or two_pass or topup"`.
Mutation-check every guard test (say which mutation fails which test). No commits, no push.
Report: design summary (stages, where each file goes, the exact allowlist), diff summary, test counts, mutation results,
anything in the ruling you could not do or found ambiguous.
