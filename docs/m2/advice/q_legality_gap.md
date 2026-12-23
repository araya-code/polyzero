# Question: decoder legality gap found in the step-7 rehearsal (decision point: legality code, before real step 7)

## Evidence
Rehearsal policy_full on the fake light release (out/rehearsal_step7; nano15, bf16, S = 35.07M, best val NLL 3.5616).
The stage's greedy eval (scripts/eval_step7.py, val_a512): 33 of 512 outputs fail the IR validator, not the kernel:
- 32 x `ir:parts.ops(array).offset: must not be zero` (polyzero/ir/ops.py:208, linear ARRAY offset == [0,0,0] after decode)
- 1 x `ir:parts.ops: too many ops (max 32)` (polyzero/ir/validator.py:192)
polyzero/model/legality.py masks grammar, limits, colour, pointer, tier, variant and width. It does not mask:
(a) a linear ARRAY offset whose three components all decode to 0 (actions.py:195/249, offset = q.vlin, decoded by q.vunlin, rounded to 4 dp);
(b) an OP token once the open part already has max_ops_per_part ops.
Training data never contains (a) or (b) (the IR validator passes every dataset program), so the target class is never masked.
Full log: docs/m2/step7/rehearsal_d58a.md (policy_full section).

## Why it matters now
legality.py is ONE module for the dataset, the loss and the decoder. A mask change alters masked_log_softmax in training
(so parity NLLs, r, plan and every registered step-7 number) and the D59 codec:legality counts. Real step 7 has not started
(waits on Arjun's sealed run), so this is the last cheap moment.

## Options
1. Fix now, before real step 7: add (a) mask on the last offset component when the earlier two decode to 0 (only the bins
   that decode to 0 after rounding), and (b) grammar mask: no OP after max_ops_per_part ops in the open part. Tests: exhaustive
   probe (every legal path decodes IR-valid for these two rules), mutation-checked; dataset re-check codec:legality 0;
   rerun rehearsal parity to confirm NLL change is tiny. Is it a D59 freeze edit (legality.py hash in codec_freeze_v1.json?)
   -> new freeze row.
2. Leave training as is; add the two checks only in the decoder (search/greedy) as a post-mask. Breaks "one module"
   (training and decoding masks differ), but needs no new freeze.
3. Leave it: beam/search in step 8 discards IR-invalid leaves anyway (6.4 % of greedy outputs lost).

## Recommendation
Option 1 if legality.py is not inside the D59 frozen file set, or if a freeze amendment is acceptable for a pure
legality tightening that changes no dataset token; otherwise option 2 with a step-8 note. Please also say whether the
other greedy failures (floating_part ~57 %, coincident_faces 8 %) need any step-7 action, or are step-8 (search + value) work.
