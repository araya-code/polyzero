# Task: tests/test_beam_v1.py::test_kernel_error_measuring_width_only_kills_its_prefix fails on wip/m2

Seen 20 Dec at 3db01ad (also before role_no_split): the fake brain's `topk_tokens` does `self.calls.pop(0)` and
raises IndexError (pop from empty list), i.e. the beam now asks for one more token than the test scripted.
1. Find with `git bisect`-style reading (no history rewrite) which commit changed the behaviour (suspects:
   3e04d02 normal_program, 3c3b670 codec_freeze, earlier width_mask / beam commits).
2. Decide: is the TEST stale (the beam is right and the script needs one more call), or is the BEAM wrong (a kernel
   error measuring width must kill only its prefix and that no longer happens)? Show the evidence.
3. If the test is stale, fix the test only and keep its intent. If the beam is wrong, STOP and report: do not edit
   decoder code; it is a design question for the senior.
Do not edit files listed in docs/m2/codec_freeze_v1.json. Never open targets/h1 or targets/h2.
Run: `CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 timeout 1200 nice -n 10 /home/arjun/polyzero/.venv/bin/python -m pytest -q tests/test_beam_v1.py`.
Report: cause, commit, evidence, diff, test counts. No commits, no push.
