# Task beam_value: LeafHead scoring in the beam (step-8 arm A complete). (train_speed and identity_9v are merged: ready.)

Already done by the senior: the exact prefix build (`state.build_prefix` -> `build(..., native=, prefix=)`) resumes op
prefixes byte-identically with transforms in op order. Keep it; every build in this task goes through build_prefix.

Goal: `decode_v1.beam(..., value_weight=0.0)` ranks children by `score = logp + value_weight * V`, V = the LeafHead value
of the child (polyzero/model/value_data.py, train_value_step7.batch_inputs), clipped to [0, 1]. value_weight = 0 must run
the existing path: no value call, no eager build, results identical to before this task.
Why this form: V is trained on one-token errors after an EXPERT prefix, so it cannot carry the cost of earlier mistakes;
logp does that. value_weight is later chosen on val-A from a pre-registered grid, not in this task.

With value_weight > 0, per expansion:
1. topk_tokens gives K tokens and the parent's trunk outputs (h, pad): reuse them, never run the trunk twice.
2. Build every child's prefix_inputs (a dead child is dropped and counted as now; END child: value_data.child_inputs'
   rule, i.e. the parent's committed canvas and no open part). Keep the built inputs: a child that goes live must not be
   built a second time.
3. One LeafHead call for the surviving children of one parent, with the shared parent memory (`leaf.memory_kv` /
   `forward_shared`). Add `BrainV1.value_shared(h, pad, children)`; its result must equal `value(...)` within 1e-5 (test),
   and the query is built by the same code as `value` (factor it out, no copy). The child's open state uses `open_step`
   on the parent's state (incremental), equal to open_state_of (test).
4. Rank by (-score, parent rank, child rank). `finished` is ordered by score and also stores logp and V.
   Layout: value_weight = 0 keeps today's (logp, tokens, program); value_weight > 0 gives (score, logp, V, tokens,
   program). scripts/identity_9v.py `_unpack_finished` reads both. Every reader of `finished` must handle both.
5. Stop rule: V <= 1 and log-probs only fall, so a live beam's descendants score at most `its logp + value_weight`. Stop
   when `finished` holds B and the best such bound <= the worst finished score. With value_weight = 0 this is today's rule.
- A checkpoint without value weights (load_weights returned missing leaf.*) with value_weight > 0 -> clear error.
- stats: leaves valued, value calls, seconds split (trunk / build / value / mask) when `timing=True` (default off).
- eval_step7: `--value-weight 0`, recorded in beam rows.
- tests/test_identity_9v.py expects `--value-weight 1.0` to be refused because beam has no such argument. That becomes
  false here: change that one assertion to a beam stub without the argument (the refusal code stays), and add one run of
  identity_9v with a real value_weight > 0 on the tiny checkpoint (--smoke) that ends SMOKE_PASS.

Tests (tests/test_beam_value.py): value_weight = 0 equals the frozen beam results (stub and small real model); shared
value = plain value; incremental GRU = full; a stub value that inverts the logp order changes the kept beams as expected;
the bound stops neither early nor late (scripted); native scalar vs None identical (tokens, scores ==); END child inputs
equal value_data.child_inputs; no child is built twice (count prefix_inputs calls).
Mutation-check: use the parent's logp only as the bound -> a test fails; rebuild a live child -> a test fails.
Smoke: eval_step7 on the 7, B 4 K 8, value_weight 0 and 1, on a checkpoint that has value weights (make a throwaway one
with scripts/train_value_step7.py on smoke data in out/, --val-split train, --no-canaries; if that needs data that does
not exist, use randomly initialised value weights and say so). Report leaves per second.
Do not change the value training, greedy, STOP D, the kernel, the judge or any bar.
Check: /home/arjun/polyzero/.venv/bin/python -m pytest -q -W ignore tests/test_beam_value.py tests/test_beam_v1.py tests/test_decode_v1.py tests/test_leaf_head.py tests/test_identity_9v.py tests/test_step7_isolation.py
