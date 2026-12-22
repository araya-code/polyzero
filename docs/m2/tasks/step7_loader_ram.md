# Task step7_loader_ram: exact low-RAM step-7 loader (D58a)
Read docs/m2/advice/20261222_0620_step7_ram.md (FINAL; implement it exactly) and docs/m2/step7_registration.md points 3-4.
Files: polyzero/model/precompute.py, polyzero/model/ckpt.py (SampleStream), scripts/train_step7.py, polyzero/data/store.py, new tests
(tests/test_step7_loader_ram.py), and scripts/ops/real_step7.py ONLY for the amended point-4 plan formula S = min(20P, 0.95 x (43,200 - 51e) x r)
rounded down to a multiple of 256,000, with e = mean (wall_s - train_s) per eval and r = training-only samples/s from the point-3 run in the chosen
dtype (update its existing formula tests; both branches of the min). Also log trainer VmHWM (/proc/self/status) at each eval (report only).
Default loader = the new one; `--loader dicts` = the old path, unchanged.
NEVER open targets/h1, targets/h2, out/sealed, out/contam_v0/held_*; never run tests/test_h1.py / tests/test_h2.py. CPU only, GPU hidden:
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 timeout 1200 /home/arjun/polyzero/.venv/bin/python -m pytest -q ...
Run your new tests plus every existing test file that imports train_step7, precompute, ckpt, store or real_step7 (grep tests/), and tests/test_step7_isolation.py.
You may measure RSS/speed of both loaders on CPU for <= 200 steps on out/rehearsal_step7/precompute (read-only; nano15; at most 1 such process at a time;
--canary-workers 0 for that measurement only). Mutation-check each new test. Commit on your branch. Report <= 25 lines: diff summary, tests, mutations,
measured peak RSS old vs new and train_s/step old vs new (CPU).
