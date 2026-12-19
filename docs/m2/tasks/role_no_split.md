# Task: role never splits a beam; role out of NLL on the 45 + 7 and regression sets (D59, due before STOP D)

Rule (docs/DECISIONS.md D59, advisor FINAL docs/m2/advice/20261220_0005_codec_freeze_roles.md):
1. In `polyzero/model/brain_v1.py` `topk_tokens`, the PART `role` field must never branch the beam: take the argmax
   of the (masked) role logits (ties -> lowest class index) and add NO role log-prob to the ranking `lp`.
   Every other field keeps its current top-k behaviour. greedy_token (k=1) result must be unchanged except that its
   returned log-prob no longer includes the role term.
2. Wherever NLL / loss is reported or ranked for the 45 + 7 sets and the regression sets (find them: grep for nll,
   eval, regression in polyzero/ and scripts/; e.g. scripts/ops/real_step7.py, eval scripts), the role field's term is
   excluded. Training loss is NOT changed (role is still trained). If a set name or caller is unclear, list it in your
   report instead of guessing.
3. Do NOT edit any file listed in docs/m2/codec_freeze_v1.json (that voids D59). Do not touch targets/h1, targets/h2.

Tests (new file tests/test_role_no_split.py), each must FAIL on the old code (mutation-check and say so):
- a tiny brain where role logits favour two roles nearly equally: topk_tokens(k=4) returns no two results that
  differ only in role; the result's lp equals the sum without the role term.
- greedy_token rows are byte-identical to the old code on a few seeded random brains.
- the eval NLL helper(s) changed in point 2 give the same value as before minus the role term.
Run: `CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 timeout 1800 /home/arjun/polyzero/.venv/bin/python -m pytest -q tests/test_role_no_split.py tests/test_brain_v1*.py tests/test_decode_v1.py` (+ any test of the files you touched), nice 10.
Report: diff summary, test counts, mutation results, open questions. No commits, no push.
