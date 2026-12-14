# M2 step 6 plan draft: all kinds + dataset v0 (for the advisor, xhigh; written 15 Dec ~03:30 during STOP C)

Source: M2_PLAN_DRAFT step 6, D45 R7 (isolation), D52 (NF lands before dataset v0), D53 R1-R14, the step-4 pilot
(docs/m2/gen_pilot: 4 kinds, yield 98.5-100 %, codec 100 % exact, coverage no gap, 16 programs/s on 4 processes).

## 1. Kinds
kinds_v1 (frozen): 4 families x (12 train + 1 held-out) = 52. Done: 4 pilots (treasure_chest, fence_section,
pine_tree, rocket). To write: 44 train + 4 held-out = 48 kinds. Bar "≥ 8 kinds per family with yield ≥ 90 %": target
all 12 per family; a kind that misses after a fair attempt is reported, and the family still needs ≥ 8.

## 2. Writers (D45 R7 pattern, step4_writer_prompt)
- 4 fresh writer subagents, one per family, each in its own export `/home/arjun/gen-writer-<family>`
  (scripts/gen_writer_export.sh at the step-6 commit, which now includes polyzero/gen with the grammar + 4 pilots).
  Same isolation rules as step 4 (no targets/, no other repo dirs, no git, no web; tool log audited afterwards).
- At most 2 writers at a time (the 2 x CPU-4 rule); waves: (medieval_fantasy, nature) then (buildings, scifi).
- **grammar.py is frozen for writers.** Family helpers go in `polyzero/gen/parts_<family>.py`; a needed grammar change
  is described in the report, and I make it once between waves (re-running the pilot report: no pilot program may
  change, canonical hash equal).
- Write paths: `polyzero/gen/kinds/<kind>.py`, `polyzero/gen/parts_<family>.py`, `tests/test_gen_<family>.py`,
  `out/gen_<family>/**`. The held-out kind is written by the same writer (report-only, never trained).
- Per kind, the step-4 bars: yield ≥ 90 % per budget x preset over 200 seeds; codec round trip 100 % (IoU ≥ .995 +
  full gates; exact count reported); contact/flush asserts; Blender parity ≥ 20 programs per kind (FAIL, not skip, with
  POLYZERO_REQUIRE_BLENDER=1); determinism under PYTHONHASHSEED 0/1; `hard` tag shares pooled per family over the kinds
  that allow each tag ≥ the step-4 bars (tilted 24, open_frame 29, small_colour 29, thin 27, axisym 13 %).
- Integration (me, in polyzero-m2): copy the four outputs, audit each writer's tool log for isolation, run the merged
  report on all 52 kinds + pytest; any kind under a bar after merge = reported, not tuned against anything but its
  own generator report.

## 3. Structure shares vs the 45 (M2 plan: "pooled ≥ the 45's")
Pooled over the 48 train kinds (equal weight per kind x budget x preset), each tag share (target_features) ≥ the 45's
share, as already computed for D45 (config features quotas; not the H2 quotas, which writers never see). Missing ->
add presets weight to `hard` in the dataset mix (section 5), never change the 45's numbers.

## 4. Contamination (D45 R7; Arjun runs the H1/H2 part)
`scripts/gen_contamination.py`: for every generated program (dataset v0 candidates), the normalised cross-IoU
(bench.m1_targets.normalised: bounding-sphere scale, the target's rig, judge.res 128, mean orbit IoU) against a
reference set, and a canonical-hash match. Drop on IoU ≥ .80 or a hash match.
- Against the 45 ∪ the 7: I run it (seen sets).
- Against H1 ∪ H2: Arjun runs `--refs h1 h2` himself; the script prints and writes ONLY counts per kind (dropped,
  checked) and the dropped program ids (generator kind/budget/preset/seed: never a target name, image or score).
- > 10 % dropped in a kind -> advisor.
Cost estimate: 80k programs x 102 refs x 1 orbit render -> must be cheap: render each program once per rig at 128
(silhouettes only), compare against cached reference silhouettes; pre-filter by bounding-box aspect (|log ratio| > .7
on any axis = cannot reach .80) before rendering. Measure on 2k first.

## 5. Dataset v0
- 80k train programs + val/test 5/5 by seed (seed ranges disjoint: train 0..71999 mapped per cell, val, test), plus each
  held-out kind (report-only) 1k.
- Mix: uniform over kind x budget (allowed budgets), presets plain 20 / varied 50 / hard 30 %.
- Every program in the D52 O1 normal form (NF applied before tokenising), full gates pass, contamination-filtered,
  deduplicated by canonical hash (duplicate report per kind).
- Stored: YAML (NF), action tokens (actions_v1), per-part masks, target renders at the training views/res (sizes
  measured on 2k first; cap 100 GB), manifest with every sha256 (generator code, kinds_v1, actions.py, config, NF).
- Scaling rule (M2 plan): train on 10k/20k/40k/80k; if generator-val loss still drops > 5 % from 40k to 80k, grow
  toward 200k.
- H2 coverage flags: a second fresh subagent sees only the H2 names + kinds_v1 and writes covered/uncovered per H2
  prop (report-only); I never see H2 beyond its aggregates.

## 6. Questions for the advisor
1. One writer per family (12 kinds each) vs 2 writers per family (6 each): context load vs consistency.
2. Grammar frozen for writers with one change window between waves: OK, or let writers extend grammar in a
   namespaced way?
3. Contamination cost/approach above (silhouette-only compare, aspect pre-filter): exact enough for "normalised
   cross-IoU ≥ .80"? Should the filter use the full orbit or the 4 training views?
4. Preset mix 20/50/30 and 1k per held-out kind: fine, or pre-register something else?
5. Order vs step 7: start nano training on the first 20k while the rest is generated?
