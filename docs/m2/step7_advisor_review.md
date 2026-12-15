# Advisor review (xhigh), 15 Dec: M2 step 7 plan draft (train nano5 / nano10 / nano15 under one protocol)

**Verdict: APPROVE WITH CHANGES.** The skeleton is right: codec first, then brain changes, the p48 regression, the
loader measurement, a debug shakedown, no real run before the v0 manifest sha, STOP D, 9(v) before step 8, and the
trunk never re-chosen by step-7 scores. But four design errors would waste the GPU runs or leave step 8 without a
usable leaf evaluator (F1-F4). Changes 1-7 block any brain/trainer code beyond the codec bake-off. Changes 8-16 block
the first real training run. The pre-registration row (change 16) gets a delta check by the advisor before the first
real run, not a full re-review.

Read only: the plan; DECISIONS D45, D47, D50 (+ result), D51, D52 + the O1 / O2 / control-arm amendments, the "STOP C
re-measure (run named)" row, D53; advisor_stopc2_review.md; M2_PLAN_DRAFT.md; step6_plan_draft.md;
polyzero/model/{brain,actions,leaf}.py; polyzero/ir/ops.py; scripts/{nano_spike_v1,leaf_sibling_build,build_dataset_v0}.py;
scripts/ops/stopc2.sh; nano_spike_v1.md; design_study_leaf.md; APPROACHES Q8-Q10. Nothing under targets/h1, targets/h2
or any H1/H2 run row or log was opened.

## 1. Findings (with evidence)
- **F1 Canvas drift (blocking).**
  - Plan (D) and the brain.py defaults use 6 views and grid 8 (64 canvas tokens).
  - STOP C measured views 4 and grid 4 (16 tokens):
    - stopc2.sh line 57: `--views 4 --grids 4`;
    - D50(3): "Fixed: ... views 4, grid 4";
    - nano_spike_v1.md: the design candidate is "views 4, canvas grid 4".
  - The plan's canvas grows the trunk sequence from 78 to 126 tokens and the CNN by 1.5x.
  - nano15 has **0.256 ms per valued child of headroom**: 358.1/s is 2.793 ms; 328/s is 3.049 ms.
  - Result: the trained trunk could not run at the STOP C rate.
- **F2 Value (blocking).**
  - Step 8 arm A values children with the STOP C **LeafHead**, not the trunk's linear value:
    - value-only, 2 decoder layers over the parent memory;
    - query = summary + new part + child canvas (leaf.py; the spike's `prefix_head` rows).
  - The plan trains the trunk value on expert prefixes only, so the head never sees a bad sibling and cannot rank the
    K = 16 siblings.
  - The "IoU of the prefix" target cannot tell siblings apart for PART/PRIM tokens (they add no geometry), nor for
    siblings inside a part when the canvas shows committed parts only.
  - M2 plan blocking fix 4 says "Judge score of the current state (prefix **or perturbed**)". The proxy drops both
    "perturbed" and the Judge.
- **F3 Open part: training and search disagree (blocking).**
  - The plan assumes the canvas shows completed parts only.
  - The STOP C harness builds the open part and renders it at the **world origin**: in
    `leaf_sibling_build.complete()`, POSE 0/0 decodes to world identity.
    - The comment at line 273 ("parent's frame") is wrong; the module docstring ("world origin") is right.
  - If step 7 trains on committed-only canvases while step 8 renders open parts at the origin, the network sees
    different inputs in training and in search.
- **F4 Codec vs heads (blocking).**
  - `brain.fields()` has no head for:
    - face and edge selectors, extrude mode;
    - array mode, count and axis; the radial angle;
    - bevel segments; loopcut, taper and mirror-op axes;
    - rings, subdiv and minor_segments.
  - Torus `thickness` and the radial `angle` travel **raw** (unbinned) in the tokens.
  - So the dict round trip is exact, but a classification policy cannot emit these fields (R3: the codec restricts
    what the model can build).
  - The residual head is one linear from the summary (RESIDUALS = 11), not one per bin.
  - Every field head reads only the summary:
    - the fine bin is not conditioned on the coarse bin;
    - op fields are not conditioned on the op kind.
- **F5 Duplicate heads.**
  - The stop BCE duplicates END in the token head. END is legal only after POSE (the AFTER table).
  - The blueprint head predicts the budget tier, which is an input condition ("conditions, not predicted").
- **F6 Part features.**
  - PCA axes are ambiguous in sign and order (boxes, cylinders) and cost time per child.
  - The STOP C part encode was a **stub** (spike docstring), so the real feature cost is not in the STOP C numbers.
  - "The STOP C numbers stand" is therefore not yet evidence.
- **F7 Unmeasured combination.** ".983 at 2048 effective" was measured with **size 256**, not 128 (M2_PLAN_DRAFT,
  actions_v1). Coarse 64 + fine 32 + size 128 has never been measured.
- **F8 Freeze order.**
  - build_dataset_v0 `candidates` checks the round trip with the draft codec.
  - The manifest records the sha of actions.py.
  - Yet NEXT_SESSION puts the codec freeze after the manifest freeze. These contradict each other.
- **F9 Canaries (R5).**
  - `final()` excludes canaries only by the (kind, budget, preset, seed) key.
  - Known-good canaries come from seed offset 2,000,000, so the key test never fires.
  - A training program with a canary's NF hash would be trained on. Plain cells make this likely.
- **F10 Protocol gaps.**
  - Not fixed in the plan: total samples S, eval cadence, early stop, selection metric.
  - The fallback "halve the steps for nano5/nano10" breaks "one protocol and checkpoint rule". The STOP C row makes
    each a live contingency: a 9(v) failure means nano5 becomes the trunk.
- **F11 9(v) gaps.**
  - 9(v) needs the arm-A beam decoder (B 8, K 16, scalar arm vs numpy), which the plan does not build.
  - "Usable checkpoint" is not defined.
  - The consequence of a failure (nano5 before any step-8 run) is not stated.
- **F12 STOP D gaps.** Missing:
  - the IoU definition;
  - "a failure counts 0";
  - the fp32 CPU path;
  - the M2 plan's compute re-check;
  - "one look at test".
- **Nit.** `PolyBrain.forward` builds its padding masks on the CPU (`no()`), which breaks on the GPU. Fix it in the
  shakedown.

## 2. Answers to section 3

### Q1 (A): translate freeze
Resolution and frame are two separate questions.

**Resolution: yes, coarse 64 x fine 32 per axis.**
- 2048 uniform bins over [-1, 1]·D, index = 32c + f.
- The fine head is conditioned on the chosen coarse bin.
- The residual is in fine-step units, clipped to ±0.5 at decode.
- Use it for every translate-like field: POSE, PRE and the linear array offset.
- At 0.001 D resolution, parent-size normalisation is no longer needed for resolution. Drop it, which removes the
  out-of-range risk.

**Frame: a pre-registered bake-off.**
- Variants:
  - W = world frame, as now;
  - P = POSE translate and rotate in the parent's frame, same [-1, 1]·D range (root parts are the same in both).
- Prior is P:
  - the generators write programs parent-relative;
  - a parent error moves the whole subtree rigidly, so contact is kept;
  - tilted subtrees need no world rotation.
- Risk of P: offsets read from the image must be rotated into the parent's frame.
- Rule, written down before the bake-off runs: **choose P iff all three hold, else W:**
  - jitter full-gate pass(P) ≥ W's;
  - jitter mean IoU(P) ≥ W − .01;
  - bins-only mean IoU(P) ≥ W − .005.
- Optional, only if the trainer is ready before `final`:
  - a nano5 debug A/B on pilot + wave-1 programs, ≤ 2 x 3 h of GPU, weights deleted;
  - it overrules the bake-off only at val Fast IoU ≥ +.01.
- Bins-only + jitter evidence is enough to land the choice: it is proven non-restrictive by round trip (R3), and it
  is reversible at re-train cost, because the data are programs (R13).

**Size:** 128 log bins only if the size-only bins-only mean IoU ≥ .99 on the pooled set; else 256 (F7).

**What to freeze:** `default.yaml model.actions_v1`, plus `docs/m2/actions_v1_fields.yaml`, plus a DECISIONS row with
the sha256 of actions.py, normal_form.py, width_mask.py, the config section and the field table. Contents:
- token types and the AFTER grammar, moved into the codec as the one source;
- relaxed NF and `part_order`;
- the **field table**: for every field of every token, its head, classes, binning, range, residual and clip, and its
  conditioning order;
- translate: frame, coarse, fine, range;
- size bins and range;
- rotate 7.5°;
- length: 32 log bins over [0.0005, 0.5]·D (O1 rule B for the width fields);
- unit: 32 bins;
- the raw fields, binned:
  - torus thickness: unit bins over its limits + residual;
  - radial angle: categorical if the corpus has ≤ 16 distinct values, else unit bins over (0, 360] + residual;
- categorical classes from the IR limits for segments, rings, subdiv, minor_segments, bevel segments and array count;
- 8 face selectors; 3 edge selectors + ring_N up to the measured maximum;
- 48 part tokens maximum; palette 8;
- the role vocabulary:
  - taken from the merged train kinds' blueprint roles after wave 4;
  - other roles, and every part of the 45 + 7, map to "other".

**Evidence that must exist first** (seen sets only: the 45 + 7, pilot 5,400, the merged kinds):
- (a) Exact round trip with residuals, 100 %: faces and seams equal, |dv| ≤ 1e-4 m, full gates. Run it on the 45 + 7,
  the pilot 5,400 and every merged kind's 200-seed cells.
- (b) Head round trip:
  - tokens → (class, residual) → tokens is identical for every field;
  - the head-level bins-only decode equals the codec's bins-only decode.
- (c) Bins-only table for W and P (size 128 and 256):
  - mean / p5 / min IoU (judge v1 mean orbit IoU, res 128, the target's rig);
  - full-gate pass, with contact separately;
  - per-field attribution.
- (d) Jitter table, fixed seed. Perturbations:
  - ±1 fine bin on every binned field;
  - 1 coarse bin on 5 % of translates;
  - ±1 class on 5 % of rotates.

  Reported: mean IoU, full-gate pass and contact pass.
- (e) Legality: 0 real tokens masked (grammar, width rule B, colour, pointer); `check_real` on every program.
- (f) The p48 regression report (change 7).

### Q2 (B): the current part so far
Neither 16 tokens nor a bare GRU. Use **one open-part token**:
- It uses a spare TOKEN_KINDS slot.
- Content: PartEncoder(features of the open part built in its own local frame, plus an "open" flag), plus a GRUCell
  state over the part's emitted tokens.
  - The GRU resets at PART.
  - Its input = embeddings of the token type, op kind and field classes, plus the residual scalars.

Why:
- It is exactly the "new part" query token that the STOP C leaf head already has (query = 2 + grid²).
- The trunk grows by 1 token (78 → 79) instead of 16. Sixteen tokens would add +20 % memory length, which nano15's
  0.256 ms headroom may not survive.
- The GRU is incremental: one O(d²) step per child, its state cached per search node.
- The open part's features are needed per child anyway: the width mask already builds the part.

**Canvas = committed (posed) parts only**, as the plan assumes.
- Declare it now as the step-8 leaf rule (a D52 amendment, before step 8).
- Children inside a part skip render, rgb and CNN and reuse the parent's canvas tokens. Only POSE children are
  rendered. Rendering at the world origin carries no placement signal and costs ~1 ms per child.
- One shared function each (`state_canvas`, `open_part_features`) for the data precompute and the search, with a
  byte-identity test.

### Q3 (E): value
**Train the value in step 7**, as the STOP C LeafHead, not the trunk's linear head. Arm A, the D52 step-8 default,
cannot run without it, and step-8 rollouts are the expensive way to get it. Not the plan's proxy.

**Labels:** one-token perturbations of the expert program.
- At 8 fixed-seed positions per train program:
  - 2 siblings of the same token type (and op kind), drawn by the frozen STOP C empirical rule
    (token_field_hist.json);
  - plus structural siblings where the grammar allows them (early POSE, early END).
- The sibling token replaces the expert's token, and the expert suffix is kept.
- A kernel error gives label 0 and is counted.
- Label = judge v1 **shape** term (no gates) of the full perturbed program vs the target, by the numpy reference
  kernel + judge (R4).
- The expert child's label is 1.0 by construction.

**Training:**
- MSE loss.
- The LeafHead reads the trunk memory **detached**, so the value can never hurt the policy that STOP D measures.
- Drop the trunk's linear value head.

**Cost, box and fallback:**
- Measure the cost on 2k programs first; box 3 h on CPU-16.
- Fallback (pre-registered): 1 sibling per position; if that still does not fit, the mean orbit IoU at res 64 on the
  4 canvas views.

**Reported on val-A** (D53 calibration; no bar):
- MAE;
- 10-bin reliability;
- within-sibling Spearman;
- top-1 sibling accuracy per position class (same op / next op / new part / pose).

**Canaries** run before and after label generation, because the Judge is in the loop.

**Record:** this amends M2 plan item 4: "current state" becomes "final shape score of the one-token-perturbed expert
program".

### Q4 (F): on the fly vs stored
**Store.** With a committed-only canvas, the state changes only at POSE.

**Size:**
- Per program: the target + one state per committed part, each 4 views x 64² of uint8 palette indices = 16 KB.
- About 8-11 states per program → ~12-16 GB raw for 89k programs, ~3-5 GB compressed. Measure on 2k (step 6
  item 14).
- The plan's 60 GB assumed 6 views of RGB.

**Also stored:**
- part features per committed part;
- open-part features and legality masks per position;
- value labels.

All of it goes through store.py shards with sha256s, in a step-7 data manifest that points at the v0 manifest sha.

**How it is built:**
- The precompute uses the numpy reference kernel and the reference raster.
- It goes through the **same incremental composite function** that step 8 uses.
- Byte-identity test against the leaf path on ≥ 200 programs, every position; the composite mismatch must be 0.

**Gains:**
- training is GPU-bound;
- the CPU stays free for step-6 and step-8 work (the 2 x CPU-4 rule);
- runs are deterministic, with provenance.

**Fallback: on the fly**, only if the store is > 30 GB or the precompute takes > 3 h on CPU-16.
- Workers then walk each program's positions in order with BuildCache(prefix=True), into a shuffle buffer.
- Never "one random index per program per draw": that rebuilds the prefix from scratch for every sample.

**Sampling:** every (program, position) once per epoch, shuffled. The quotas already balance the program mix.

### Q5 (G): hyper-parameters and time box
Mostly sane for 5-15 M parameters on a 16 GB card. Memory is no constraint (~80 tokens, batch 256).

**Estimate** (the shakedown must replace it):
- nano15 is about 7 GFLOP per sample (fwd + bwd).
- At 8-15 TFLOPS effective in bf16 that is ~1-2k samples/s.
- At 3.3 M positions per epoch, 12 h is about 13-20 epochs.

**Required:**
- (i) S, the number of samples:
  - fixed from the shakedown rate;
  - identical for all trunks and all subsets;
  - keep the best val-A checkpoint; eval every 2 % of S;
  - early stop after 15 % of S with no improvement, so the 10k/20k runs do not overfit for 12 h.
- (ii) Precision: bf16 only if a 2k-step parity run vs fp32 is within 1 % on val loss with no NaN; else fp32.
- (iii) No weight decay on norms, biases or embeddings.
- (iv) Batch 256:
  - 512 only if the shakedown shows the GPU < 70 % busy and parity holds, with lr x √2;
  - frozen before the first real run.
- (v) Run hygiene:
  - checkpoint every 30 min; resume allowed and logged;
  - watchdog + a hard timeout = box + 10 %;
  - evaluation runs fp32 on CPU-4 with the GPU hidden.
- (vi) Box:
  - 12 h per run;
  - step 7 = 4 required runs (nano15@80k, nano15@40k, nano10@80k, nano5@80k), ≈ 48 GPU-h;
  - 10k/20k only in idle GPU windows (report-only; the scaling rule needs only 40k vs 80k).
- Fallback (R12):
  - if S does not fit the box at the measured rate, cut S for **all** trunks before launch;
  - never give nano5 or nano10 fewer samples;
  - a box overrun mid-run → the best checkpoint so far is used, and the overrun is recorded.

## 3. Required changes
1. **Canvas = the STOP C setting.**
   - 4 views, res 64, grid 4 (16 tokens), fp32 CPU inference.
   - A fixed view list in config. Not `rig[:4]`: that is azimuth 0-135° at 20°, half an orbit.
   - Proposal: D32 level front, left and top, plus the game camera. Same view count, so the same cost.
   - View masks off in the main runs: the gate condition is full views. The mask cond token stays wired and constant.
   - A D32 masked fine-tune is report-only, after STOP D.
   - Any other view count or grid needs a new spike and a STOP C regression first.
2. **Codec freeze per Q1:**
   - the field table; coarse/fine; the frame bake-off with its rule written down first; size by measurement;
   - the raw fields binned; the role vocabulary after wave 4;
   - evidence (a)-(f); a DECISIONS row with the shas.
3. **Freeze order:**
   - `candidates` may run under the draft codec;
   - the codec is frozen before `final`;
   - `final` re-runs every program's round trip under the frozen codec, excluding and counting failures (R13);
   - the manifest then records the frozen sha.
4. **Heads:**
   - conditional field decoding (token type → op kind → fields; the chosen type and kind are embedded into the
     summary, teacher-forced in training; fine conditioned on coarse);
   - per-bin residuals (loss on the true bin; decode reads the chosen bin);
   - one legality module for dataset, loss and decoder: grammar, limits, colour < palette size, pointer to existing
     parts, the upstream op-kind/selector mask, width rule B;
   - a masked log-softmax everywhere;
   - stop = the token head's END probability;
   - blueprint = part-count class only;
   - no trunk value head.
5. **Open part per Q2:**
   - one open-part token;
   - a committed-only canvas, declared as the step-8 leaf rule;
   - shared functions and a byte-identity test.
6. **Part features:**
   - replace PCA by the part's world frame rotation (6D) + local AABB extents (exact, from the build);
   - add order-index and parent-index embeddings;
   - mirrored parts: the union AABB of the part and its twins, plus the mirror flag;
   - one function for precompute and search, cached by the D30 digest.
7. **p48 regression spike before the first real run, with the real architecture:**
   - real per-child features, the GRU step, the conditional heads, per-bin residuals;
   - the committed-only canvas, using the position-class mix from the sibling harness;
   - its changed flags written down before it runs;
   - run alone at load < 1, as a report;
   - nano15 < 328 → advisor before any training. Never re-choose the trunk silently.
8. **Value per Q3.**
9. **Data per Q4.**
10. **Hyper-parameters and boxes per Q5.**
11. **Canaries (R5):**
    - also exclude by **NF hash**: a training program with a canary's hash is dropped and counted, or the canary is
      replaced before the freeze; add a test;
    - check the canaries.jsonl sha at launch;
    - check the canaries at launch, at every checkpoint, around value-label generation and at STOP D;
    - a miss stops the run.
12. **R6 regression sets:**
    - a model update = a checkpoint becoming, or replacing, the step-8/gate trunk;
    - regression sets: val-A NLL; val-A Fast IoU on a fixed, stratified 512-program subset; the 7's Fast IoU;
    - fail on a regression > 1 % NLL or > .005 IoU vs the incumbent;
    - old weights kept (undo); the 45 is report-only.
13. **Selection and scaling:**
    - one rule for all trunks: the lowest val-A policy NLL per token, summed over the fields each token uses;
    - val-A Fast IoU and the 7 are reported;
    - never test, val-B, H1, H2 or the 45;
    - scaling: (L40 − L80)/L40 > 5 % on the best-checkpoint val-A NLL (same S, same early stop) → advisor, for growth
      toward 200k;
    - step-8 arm runs then wait for the grown checkpoint.
14. **STOP D, pre-registered:**
    - setup:
      - the selected nano15 checkpoint;
      - greedy decode (policy + residuals + masks), no refine, no value;
      - fp32 on CPU-4, GPU hidden;
    - measurement:
      - every test-split program, once;
      - IoU = judge v1 mean orbit IoU at res 128 in the target's rig, by the numpy reference kernel;
      - any failure = 0, counted;
    - reported: per family, kind and budget; held-out kinds; the 7; the 45; the compute re-check;
    - one look at test: a fix round means a new run, and both are reported;
    - fallback:
      - one inputs/codec fix round ≤ 2 days;
      - then advisor + Arjun. Step 8 may still proceed, since the gate is on Standard with refine.
15. **9(v):**
    - build the minimal arm-A beam decoder (B 8, K 16, LeafHead, BuildCache native="scalar" vs numpy), its code frozen
      for the identity run;
    - "usable checkpoint": greedy decodes build on ≥ 40/45 and val-A Fast IoU ≥ .5;
    - D44(11) byte identity;
    - failure → nano5 before any step-8 run.
16. **Pre-registration, provenance and isolation:**
    - one DECISIONS row before the first real run: S, cadence, selection, scaling, STOP D, the value-label
      definition, boxes and fallbacks, the codec shas;
    - provenance on every checkpoint and eval row (R11):
      - code: git sha with a clean tree under polyzero/;
      - data: the v0 manifest sha, the step-7 data manifest sha, the actions_v1 sha, the config sha, the canaries
        sha;
      - run: torch/ROCm versions, device, dtype, seed;
    - isolation (R7, with an R9 test): the trainer and evaluator read only manifest paths and examples/; the 45 only
      through the 9(v) script; they refuse any path under targets/h1 or targets/h2;
    - rejected options go to APPROACHES (R14): 16 current-part tokens, PCA features, the trunk value head, and the
      loader if it is rejected.

## 4. Corrected order (Task List → Implementation Plan → Verification)
1. **Now, while waves 2-4 run** (seen sets only):
   - the codec bake-off and the field table;
   - head round-trip tests;
   - the freeze, before `final`.
2. **Brain changes + tests:** changes 1 and 4-6. Tests:
   - legality: the real token is always legal;
   - head round trip;
   - open-part GRU incremental = full recompute;
   - canvas byte identity vs the leaf;
   - no H path.
3. **The p48 regression report** (change 7).
4. **Measure on 2k:**
   - data precompute: bytes, CPU time, byte identity;
   - value-label cost.
5. **Shakedown on wave-1 data** (debug, weights deleted):
   - samples/s, bf16 parity, memory;
   - fix S;
   - the optional codec A/B.
6. **The DECISIONS pre-registration row** → advisor delta check.
7. **After the manifest freeze:**
   - precompute v0;
   - train nano15@80k;
   - 9(v) harness and identity;
   - STOP D (nano15);
   - nano15@40k (scaling rule);
   - nano10@80k and nano5@80k, before any step-8 arm run. They may overlap step-8 development, but never a CPU-4
     timing run.
   - 10k/20k only in idle GPU windows.
8. **Verification:**
   - pytest green;
   - every bar above reported with its pre-registered rule;
   - the advisor gives STOP D PASS/FAIL from the recorded rows.

## 5. D53 check
| Rule | Status in the draft | Fix |
|---|---|---|
| R1 | No pre-registration of S, selection, scaling, STOP D details or the value definition | Change 16, before the first real run |
| R3 | Raw fields; heads missing for many fields | Changes 2 and 4 |
| R4 | Value proxy is not the Judge; STOP D IoU undefined | Changes 8 and 14 |
| R5 | Canaries excluded by key only; checkpoints not listed | Change 11 |
| R6 | Not defined for step 7 | Change 12 |
| R7 | Selection is correct; no path guard | Change 16 |
| R9 | Tests missing for H paths, canary hashes, canvas parity, legality | Changes 2, 5, 11 and 16 |
| R11 | Provenance missing | Change 16 |
| R12 | Per-run box only; the fallback breaks "one protocol" | Change 10, plus the fallbacks in changes 8, 9 and 14 |
| R13 | Features and renders from the NF build | Changes 3 and 9 |
| R14 | Rejected options not listed | Change 16 |
