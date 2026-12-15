# Task canary_corrupt: synthetic bad canaries for every family (ADVISOR_QUEUE Q1, ruled; D53 R5)

Goal: every family always has 16 bad canaries over >= 4 distinct gate reasons, even when its generators never fail.
Read first: scripts/build_dataset_v0.py (`_evaluate`, `evaluate`, `good_canary_jobs`, `pick_canaries`, `candidates`,
`select`), scripts/canary_check.py, polyzero/judge/checks.py (the gate codes), tests/test_dataset_v0.py.

Files: new `polyzero/data/corrupt.py`; changes in build_dataset_v0.py and canary_check.py; tests.

Interface:
- `corrupt.CORRUPTIONS`: ordered dict name -> function `(program, cfg) -> Program` (a new object; the input is not changed;
  deterministic, no randomness). One corruption targets one gate, e.g.
  - `float_part`: move one leaf part up by 2 x the program's AABB diagonal (floating gate);
  - `duplicate_part`: add a copy of a part at the same pose (duplicate / coincident surface gate);
  - `bury_part`: add a small box fully inside a closed solid part (hidden part gate);
  - `over_budget`: add one attached part with more triangles than the tier allows (triangle budget gate).
  Choose the final 4-6 from the gate codes that exist; each must build and stay a valid PolyIR program, so the verdict
  is a GATE verdict, not `error:*`. A corruption that cannot apply to a program raises `NotApplicable`.
- A canary row may carry `"corrupt": NAME`. `_evaluate` accepts a 5th job element for it through ONE code path: generate ->
  corrupt (if asked) -> the same gates. Mind that `evaluate` already uses job[4] as the `force` flag: keep the existing
  4- and 5-element calls working and give the corruption an unambiguous form (for example a job object or a 6th field).
  A row without `corrupt` must be byte-identical to today's (R2), the row keys included.
- `canary_check._job` passes the corruption on, so a frozen synthetic canary is re-evaluated exactly. KEYS stay.
- `pick_canaries` stays as it is for natural rows; new `bad_canaries(natural, synthetic, per_family=16, min_reasons=4)`:
  at most per_family // 2 natural ones (pick_canaries' round robin), then synthetic ones round robin over the corruption
  names until 16; distinct raw hashes; deterministic. Synthetic jobs = the family's good-canary jobs that passed x the
  corruptions. Fewer than 16, or fewer than 4 distinct reasons -> RuntimeError naming the family (no silent shortfall).
  The torch re-check of bad verdicts covers the synthetic ones.
- `candidates_meta.json` gets `canaries: {family: {good, bad_natural, bad_synthetic, reasons: {reason: n}}}`.
- `select`: a canary's key is (kind, budget, preset, seed). A synthetic canary's seed is at CANARY_OFFSET, so no
  candidate matches; its raw_hash is excluded as for natural ones. Prove both in a test.
- Do not touch the judge, the kernel, the generators, any gate or any bar. Never open targets/h1 or targets/h2.

Tests (tests/test_canary_corrupt.py + small additions to test_dataset_v0.py):
1. Each corruption on 2 programs of each registered family: the program builds, the targeted gate code is in the verdict,
   the uncorrupted program passes, the input object is unchanged, two calls give the same canonical hash.
2. A family with zero natural bad rows gets 16 bad canaries with >= 4 reasons; with 40 natural ones at most 8 are natural.
3. Too few -> RuntimeError.
4. canary_check.check passes on a file with good + synthetic bad rows (1 family, small), and FAILS when the corruption
   field is removed from one bad row, and when one gate is monkeypatched to pass.
5. Rows without corruption are identical to the current `_evaluate` (compare with a frozen copy of 6 rows made BEFORE your
   change; say how you made them).
Mutation-check: make `_evaluate` ignore the corruption -> tests 1/4 fail.

Smoke (report it): per registered family, print the count and reasons of the bad canaries built with zero natural rows.

Done when: code, tests, mutation check and smoke are done and in .task_report.md, and the Check passes.
Check: /home/arjun/polyzero/.venv/bin/python -m pytest -q -W ignore tests/test_canary_corrupt.py tests/test_dataset_v0.py tests/test_step7_isolation.py
