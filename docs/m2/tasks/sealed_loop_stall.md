# Task sealed_loop_stall: max-pass stop for the D60 sealed driver
Read docs/m2/advice/20261221_1030_sealed_loop_stall.md (FINAL ruling; implement it exactly, rules 1-6 and tests a-f) and
docs/m2/advice/20261220_2250_held_drops_leak.md. Change only scripts/dataset_v0_sealed.py and tests/test_dataset_v0_sealed.py.
NEVER open targets/h1, targets/h2, out/ (any), or run tests/test_h1.py / tests/test_h2.py.
Run: CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 timeout 1200 /home/arjun/polyzero/.venv/bin/python -m pytest -q tests/test_dataset_v0_sealed.py tests/test_dataset_v0.py
Mutation-check tests b, c, d, f (each fails on the named mutation; restore after). Commit on your branch. Report <= 20 lines: diff summary, test counts, mutation results.
