# Task codec_exact_fix (diagnose first; worker: Codex sol medium)

D54 bake-off run 1 (docs/m2/step6/codec_bakeoff_run1.json, rows out/bakeoff/run1/rows.jsonl) blocked the codec freeze:
6 of 3,082 programs miss the exact gate (rule (1) of D54, docs/DECISIONS.md line 66) in ALL four variants W256 P256 W128 P128:
market_stall small+medium, plain seed 3 (max|dv| 1.17e-4 m) and varied/hard seed 5 (1.04e-4 m); limit 1e-4 m.
Faces, seams and full gates are equal. The limit is never raised (R1).

1. Reproduce one program with scripts/codec_bakeoff.py's own functions (sources(), _exact()) on only these programs.
2. Find the exact cause: which part, field and op gives the largest |dv|, and why the residual round trip loses it
   (residual precision or clipping, an angle/size near a bin edge, a value outside size_range [0.0009, 1.0]·D or
   translate ±D, a frame/order effect, float32 somewhere...). Show numbers.
3. Propose the smallest fix and where (polyzero/model/actions.py or normal_form.py, or the generator if its program is
   outside the codec's stated range). Say whether it changes any other program's encoding (it must not change the 3,076
   that pass) and whether it changes generator output (then the kind's reports and reference hashes must be redone).
4. Implement it only if it is in codec code and changes nothing for other programs; add a test that fails on the old code.
   Run: the codec/actions tests, tests/test_codec*.py, tests/test_actions*.py, and the bake-off on market_stall only.

Rules: AGENTS.md hard rules. Never open targets/h1 or targets/h2. No commit, merge or push. CPU: at most 4 processes.
Report (last message, <= 25 lines): cause with numbers, the fix, files changed, tests run and their results.
