# M2 step 7 plan draft: PolyBrain v0 imitation (nano5 / nano10 / nano15), for advisor review (xhigh)

Status 15 Dec ~04:40 IST, written while step 6 wave 1 runs. Nothing in this plan trains before the dataset v0 manifest
sha is frozen (advisor item 15). A GPU shakedown on wave-1 data is allowed; its weights are deleted.

## 0. What is fixed already
- **Trunk:** M2 trunk nano15 (STOP C 20 % row). nano5 and nano10 are live contingencies, trained under the same protocol.
  The choice is by the STOP C rule only, never by step-7 scores (D52 item 8).
- **Brain:** `polyzero/model/brain.py`. Per forward pass, the summary token reads:
  - part tokens: one per built part, cached by D30 digest;
  - 64 canvas tokens: a CNN over views x (state RGB + difference to target RGB) at 64 px;
  - cond tokens;
  - palette tokens (up to 8).
  
  Its heads:
  - policy: factored per actions_v1 field;
  - residuals;
  - value, stop and blueprint;
  - pointer: parent part, or null.
- **Codec:** `polyzero/model/actions.py`. A trajectory is BEGIN, then per part PART / PRIM / [PRE] / OP* / ARRAY /
  [MIRROR_OP] / POSE, then END. The order is `part_order`.
- **Data:** dataset v0 = programs (kind, budget, preset, seed, NF hash, split by s mod 40). Renders are made from the
  programs (data = what is built, R13).

## 1. Decisions this plan asks for

### (A) Freeze actions_v1 numbers before any dataset tokens
The codec code still has translate = 64 linear bins x D. The STOP C proposal ("coarse 64 + fine 32 per axis", size
128) exists only as `STOP_C_PROPOSAL` in brain.py. The bins-only measurements on the 45 + 7 (M2_PLAN_DRAFT section 5):
- translate 64: IoU 0.799;
- 2048 effective: 0.983.

Proposal:
- implement coarse 64 + fine 32 (two fields per axis, one token) and size 128 log;
- re-run the round-trip tests (exact with residuals);
- re-measure bins-only IoU on the 45 + 7 and on the pilot 5,400;
- freeze the numbers in `default.yaml model.actions_v1` with a sha;
- the leaf spike's D_mean does not change (same token count). The STOP C numbers stand, because the trunk cost does
  not depend on head sizes beyond a few linear layers. The p48 regression spike is re-run anyway (regression rule).

### (B) The training unit, and the missing "current part so far" input
One forward pass predicts ONE token's fields. The canvas and part tokens show only parts that are already complete.
Within a part (PRIM, OPs, ARRAY, POSE) the model cannot see which tokens of the current part it has already emitted.

Proposal: add a "current part" token kind, using a spare TOKEN_KINDS slot:
- up to 16 tokens;
- each = embedding(token type) + linear(field bins as normalised scalars + residuals);
- padded and masked.

This adds at most 16 tokens to a sequence of about 80 + parts, so the leaf cost changes. The p48 spike is re-run for
nano15/10/5 under the frozen protocol, report-only:
- a drop below the band would be a STOP C regression;
- the regression rule then goes to the advisor before any choice changes.

Rejected alternative: render the partial part. A part without POSE has no world placement, and the render cost would
recur per token.

### (C) Part features (PartEncoder input, n_in = 64), computed from the built part (data = what is built)
- world AABB min/max / D (6);
- centroid / D (3);
- PCA axes x extents (9 + 3);
- area / D² and volume / D³ (2);
- tri count (log);
- prim type one-hot (8);
- colour index one-hot (8);
- role (embedding index, separate);
- has-array / mirror / parent depth (3);
- op counts by kind (8);
- padding to 64.

Cached by D30 digest at inference, so the cost is once per part.

### (D) Canvas inputs
- 6 Judge views (the camera rig's orbit + extra views as `brain.views` = 6), 64 px, RGB.
- Channels: state render, plus (target − state) difference.
- Per sample, one of the 1/2/4/6-view masks (D32 hooks): masked views are zero, plus a view-mask cond token.
- The target is the program's own render. For training: target = the final program; state = parts completed.

### (E) Losses
- Cross-entropy per policy field, only on the fields the target token type uses. A masked field gives no loss.
- Pointer: cross-entropy over parts + null.
- Residual: Huber, on the bins the target token uses, in units of the bin step.
- Stop: BCE (END vs not), at every step.
- Blueprint: cross-entropy (part count class + budget tier) at the BEGIN step.
- Value (final Judge score): this needs non-perfect states. Proposal: in step 7, value is trained only on the
  partial-program prefixes, with target = IoU of the prefix build vs the target (a cheap proxy, NOT the Judge score),
  as an auxiliary loss with weight 0.1. The Judge-score value comes from step-8 rollouts. Alternative: perturbed
  programs scored by the Judge (costly; defer).
- Width fields: the O1 width-fit mask is applied to the logits (illegal bins masked) both in training and at
  inference, the same function (`width_mask.legal_bins`).

### (F) Data pipeline and storage
- Per program, renders of the target plus every part-prefix state: 6 views x 64² x RGB uint8 = 73.7 KB each.
  - At about 10 parts per program, 80k programs come to about 60 GB raw. That is too close to the 40 GB-free rule
    (116 GB free).
- Proposal: render on the fly in DataLoader workers (4 CPU workers; native raster; 64 px is cheap), with a
  per-program LRU of the prefix states. Measure on 2k first (item 14):
  - store vs on-the-fly samples/s;
  - GPU utilisation.
  
  Store compressed npz only if on-the-fly is below about 2x the GPU step rate.
- Sampling: per batch, uniform over kinds, then budgets (item 12 mix). Within a program, one random token index
  (prefix) per program per draw.

### (G) Training protocol (identical for nano5 / nano10 / nano15)
- AdamW, lr 3e-4 with cosine decay and 1k warmup, wd 0.05, batch 256, bf16 autocast on ROCm, grad clip 1.0,
  seed 0. The same token budget for all three trunks.
- Scaling rule (M2 plan step 6): train on the nested 10k / 20k / 40k / 80k subsets (nano15 only; nano5/10 on 80k).
  If val-A loss still drops by more than 5 % from 40k to 80k → grow toward 200k (advisor).
- Checkpoint selection: on val-A only (val-B is reserved for the step-8 arms), plus the 7 (floors report). Never test,
  H1, H2 or the 45.
- Canaries (R5): frozen canaries.jsonl. Known-good must decode through the codec and pass; known-bad must keep failing
  the gates. Checked at every checkpoint; a miss stops the run. Canaries are excluded from the training data by key.
- Every run gets watchdog.sh on its log (the 30-min rule). GPU memory is checked before launch.
- Time box: one full 80k run per trunk ≤ 12 h on the RX 9060 XT. Fallback if exceeded: halve the steps for
  nano5/nano10 (report-only contingencies), keep nano15 full.

### (H) STOP D and the CPU path
- STOP D (as in the plan): Fast (greedy decode, no refine) mean IoU ≥ 0.85 on the generator test split (s mod 40 in
  38-39), else an advisor review of inputs/codec. Held-out-kind numbers are report-only.
- Evaluation always also runs on CPU-4 (scalar arm search kernel, numpy reference for the IoU).
- 9(v) identity (scalar vs numpy policy-builder outputs on the 45, byte identity) at the first usable checkpoint.

## 2. Order
1. (A) codec numbers + tests.
2. (B)(C) brain changes + tests.
3. Then the p48 spike regression re-run (alone, load < 1).
4. Data loader + 2k measurement.
5. Shakedown on wave-1 data (weights deleted).
6. After the manifest freeze: nano15 subsets, then nano5/nano10 at 80k.
7. STOP D.

## 3. Questions for the advisor
1. (A): is coarse 64 + fine 32 the right freeze, or parent-relative translate?
2. (B): the current-part tokens vs an alternative (e.g. a GRU over the part's tokens).
3. (E): the value proxy in step 7, or no value head training until step 8?
4. (F): on-the-fly rendering vs stored renders.
5. (G): are the hyper-parameters and the time box sane for the RX 9060 XT (16 GB)?
