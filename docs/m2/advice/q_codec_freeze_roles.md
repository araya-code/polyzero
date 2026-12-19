# Advisor question (Opus, xhigh): D54 result + codec freeze + role vocabulary (19 Dec)

## 1. D54 bake-off run 3 (code 3e04d02 = codec_exact_fix merged; same settings as run 1; out/bakeoff/run3/summary.json)
3,082 programs, 0 errors, wall 16,984 s. Copy: docs/m2/step6/codec_bakeoff_run3.json.
(1) exact: W256 P256 W128 P128 each 3082/3082 (faces+seams, dv <= 1e-4, gates equal); max|dv| 9.56e-5 m. PASS.
(2) W128 size-only mean IoU .98369 < .99 -> size bins 256.
(3) at 256: jitter full-gate pass P .18267 >= W .17716 (ok); jitter mean IoU P .69178 < W .77086 - .01 = .76086 (fails);
    bins-only P .90396 < W .93791 - .005 = .93291 (fails) -> pose_frame world.
=> W256: size 256 log bins over [0.0009, 1.0]·D (size_lo from out/bakeoff/field_stats.json), translate 2048 (64 x 32), world frame.
Run 1 (before the fix) gave the same choice; run 2/2b died in power cuts (partial, unused).
Rule D54 (docs/DECISIONS.md line 66) applied mechanically by the senior: see the lines under the table. Confirm or correct.

## 2. Role vocabulary (docs/m2/step7_advisor_review.md lines 141-143: "taken from the merged train kinds' blueprint roles after
wave 4; other roles, and every part of the 45 + 7, map to 'other'")
Measured 19 Dec (48 train kinds x budgets x 3 presets x seeds 0-2, top level, 0 failures): 286 distinct roles.
47 roles appear in >= 3 kinds: antenna arm axle band barrel base body brace canopy cap collar crossbar door engine fin finial
flange foliage foot frame fruit glow handle hub hull leg lens moss mound mount plinth pole post rail rib rim rock roof sensor
stem thruster tower trunk vent wall wheel window. Top counts: foliage 290, rock 219, trunk 200, rail 160, stem 137 ...
Today actions.encode writes role "other" for every part; build_dataset_v0 stores programs, not roles; fields.yaml roles: [other].
The dataset manifest records fields_sha256, so the vocabulary must be fixed BEFORE `candidates`.
Options:
 A. Freeze roles [other] now (role head inert); roles come in a later table version. No delay. Deviates from the review.
 B. Vocabulary = the 47 (>= 3 kinds) + other, AND plumb role values through encode/dataset/precompute before `candidates`
    (Codex task, ~1 day delay of the dataset build).
 C. (senior's recommendation) Freeze the vocabulary of B in the table now, start `candidates` at once; a Codex task plumbs
    role values in parallel: precompute regenerates each row's blueprint from (kind, budget, preset, seed) and maps its roles
    (rare ones and the 45 + 7 -> other); encode gets an optional roles map (default other, so the codec's exact gate and
    every encoding are unchanged). Must be merged before the `stores` stage of real_step7.
Questions: (a) A, B or C? (b) the ">= 3 kinds" cut, or another (e.g. >= 2 kinds, or top-N by count)? (c) anything else that must
be in the frozen table (fields.yaml header: version, frozen: true, the DECISIONS sha256 row of fields.yaml, actions.py,
normal_form.py, width_mask.py, default.yaml model section)?
Answer with a FINAL ruling first, at most 30 lines.
