# M2 "generators + imitation policy": plan draft, for advisor review before any code

**Status:** draft written 13 Dec 2026 by Claude, while the D44(10) reference rebuild ran. Nothing in it is built. M2 starts only after the M1.8 H1 gate passes (checkpoint C).

**Arjun's decisions (13 Dec):**
- **D34 approved as written** (`docs/ARCHITECTURE_V2.md`).
- **Generator families: all four.** Medieval/fantasy, buildings/structures, nature, sci-fi/vehicles. In his words: "try to cover everything so our model should be best in every kind of work". This replaces "3 categories" in D16 and D40.
- **Characters: wanted** ("every game need hero and villain"). By D34 they are Track C, which starts after the M3 pass with its own kill gate. M2 writes the character layer **spec on paper** only (D34 §7).

**Why M2.** The M1 builder is search-only: about 3–8 min per prop on 16 threads, and it rebuilds only from renders. M2 gives the system its first brain:
- **Procedural generators** make unlimited, licence-clean, gate-passing programs with known part structure (D14).
- An **imitation policy** (PolyBrain v0) learns to propose those programs from renders.
- The **M1.5 refiner** polishes the proposal.

The bet: policy + refine reaches the builder's quality in a fraction of the time (anytime value, §1.3). M3's self-play also needs a policy to improve.

## Advisor review (13 Dec): APPROVE WITH CHANGES. The corrected plan below replaces the draft's Task List and Verification
**Blocking fixes:**
1. **H2 is fully written, frozen and baselined before any generator code exists**, so the two writers are kept apart both ways.
2. **Part tokens:** D06 Large allows 96 parts, but D34 has ≤ 48 part tokens. The Nano spike measures 48 and 96 tokens and rules whether Large trains in M2; otherwise the gap is recorded as a decision.
3. **The gate must show the policy helps:** a pre-registered no-policy ablation bar, plus a learning check on the generator test split.
4. **Value in M2 = the Judge score of the current state** (prefix or perturbed). The final-outcome value comes with expert iteration in M3. M2 "Standard" = beam over blockouts + refine + keep best; no MCTS in M2.
5. **Anytime needs eval-count budgets.** A run with budget 2b replays the run with budget b, so score(2b) ≥ score(b); wall clock is a backstop only. This also closes D39(e)/D43(2) and the tri-aware backstop of D40(1).
6. **The prefix canvas is the real data cost**, about 60 renders per program. Store per-part masks (bit-packed, 128 px, blockout + final state, quantised depth) and composite them.
7. **Added:**
   - a Judge attack audit before training (§1.2);
   - Blender parity on a sample of each generator kind (D20/D23);
   - D35 record types and the `style` field on paper;
   - checkpoints chosen on generator val + the 7 only;
   - decision D45 and an IMPLEMENTATION §8 fix ("3 categories");
   - a time box.

**Action space `actions_v1`** (numbers in default.yaml; STOP C):
- **Conditions (not predicted):** budget tier, view mask, palette (≤ 8 colours sorted by pixel share), target scale D.
- **Normal form per part:** prim → detail ops → array → mirror-op → one pose xform last (as the D30 cache).
  - **Measured 13 Dec (`polyzero/model/normal_form.py`, for STOP C):** this strict form expresses 38/45 + 5/7 programs (83%, under the ≥ 90% target); every miss is an offset ring (translate, then radial array / mirror op: tripod legs, chair star, drone arms, palm fronds, windmill sails, well stones). Allowing **one pre xform after the prim** (prim → pre xform → details → array → mirror-op → pose) expresses 45/45 + 7/7, every rewrite building identically (faces equal, vertices ≤ 1e-4 m). Proposal for STOP C: the relaxed form, with PRE(translate + rotate, same bins as POSE) in Phase B.
  - **Codec draft measured 13 Dec (`polyzero/model/actions.py`, the 45 + the 7, ~21 tokens per program):** with residuals every program rebuilds at IoU 1.000 with the same gate results. **Bins only** (what a policy emits without its residual head): plan bins (translate 64 over ±D, size 64 log) mean IoU **0.791**, min 0.384. Per field (bins only for that field, others exact): POSE translate 0.799 (the cause), size 0.970, PRE 0.982, array offset 0.993, detail ops 0.996, POSE rotate 0.997. Finer translate bins: 128 → 0.878, 256 → 0.926, 512 (+ size 128) → 0.957, 2048 (+ size 256) → 0.983 (min 0.939). Absolute world bins put the error in units of D, so small parts detach. Proposal for STOP C: translate as coarse 64 + fine 32 per axis (2048 effective; two tokens) or parent-relative, normalised by the parent's size; size 128 log bins; the residual head stays required (bins alone never reach 0.995). A reorder is accepted only if the build is identical; otherwise the program is left out of the imitation data and counted. No xform scale: size goes into prim.size.
- **Phase B (blockout), per part:**
  - PART(parent ptr, colour ptr, role from a closed vocab of ~64 + other, part_mirror)
  - PRIM(type, segments 3–16, size: 64 log bins over [0.005D, 1.0D] + residual)
  - ARRAY(none | linear | radial)
  - MIRROR_OP
  - POSE(world translate: 64 bins + residual; rotate: 3 × 48 classes of 7.5° + residual)
  - then the next part or END_BLOCKOUT.
- **Phase D (detail):** per part, OP from {taper, loopcut, extrude, inset, bevel, END_PART} with masked semantic selectors and bins + residual, then END_PROGRAM.
- **Decoding:** an autoregressive per-op parameter decoder; invalid actions are masked using the validator's rules; world poses are converted to parent-relative xforms.
- **Amendment (D52 O1, 14 Dec): width-fit mask + width normal form.** "Invalid actions" now also covers kernel
  feasibility of widths: for an inset width, a bevel width or an extrude inset, w_max of the (part mesh before the op,
  selection) comes from `kernel.width_fit.op_wmax` (closed forms off the inset/bevel prep records; bevel planarity by a
  sampled + bisected scalar check). Mask rule B (`model.width_mask`): length bin k is legal iff floor4(w_max) >= 1e-4 and
  bottom4(k) <= floor4(w_max); the residual is clipped to its bin ([-step/2, +step/2], the codec's width fields too) and
  the decoded width capped at floor4(w_max). No legal bin -> the op kind / selection is masked upstream (never an
  all -inf row). Extrude inset 0 is always legal. Data: every program is stored in width NF (`kernel.width_nf`: clamped
  width -> round(use, 4); clamp to nothing -> op dropped; extrude-inset to nothing -> inset 0; empty selection -> op
  dropped), NF verified (0 repairs, idempotent, same faces/seams/frames, |dv| <= 1e-4 m, gates re-run); w_max and the cap
  are stored per width op; the dataset builder asserts every real width bin is legal and round-trips (`check_real`);
  training uses the masked log-softmax with the same functions. The D22 clamp stays as the backstop (refine,
  hand-written programs). Evidence docs/m2/o1/.
- **Part order:** topological. Among ready parts, the largest posed-AABB diagonal first (0.01D); ties go to lower z_min, then the content hash. Mirrored parts are emitted once; array copies are never separate parts.
- **Round-trip bar:** encode → decode → build gives IoU ≥ 0.995 on every generated program, with all hard gates still passing. Expressibility of the 7 and the 45 is reported (target ≥ 90%).

**Corrected Task List** (time box: 4 weeks for steps 1–8 after checkpoint C; overrunning means a recorded advisor + Arjun review):
0. **Records:**
   - D45 (four families; characters stay Track C; credits for M3; this gate);
   - fix IMPLEMENTATION §8;
   - `m1.8-gate-2` code = the search-only baseline. The search-only mode stays byte-identical, proven by frozen-copy identity tests as in D44(10).
1. **H2:**
   - 48 props: 12 per family, each 4 tier 1 + 8 tier 2, budgets 5 tiny / 5 small / 2 medium; D40(2)-style structure quotas.
   - The writer is a fresh subagent. It gets the IR spec, the 7, the 4 family *names* and the quotas. It never sees the kind list, this plan, targets/, out/ or docs/m1_gate.
   - Before the freeze: gates and export pass; distinctness ≤ 0.80 within H2 and against the 45 ∪ H1 ∪ 7; T = max(0.85, max cross-IoU within H2 + 0.05).
   - Freeze: sha256 manifest, tag `h2-freeze`.
   - Then the **H2 baseline**: the frozen M1.8 builder, CPU-16, idle, overnight, one run.
   - The ablation harness is code only; it runs at the gate.
   - Main Claude never opens H2 and sees only aggregate numbers.
2. **Store + Judge freeze:**
   - `polyzero/data/store.py`: JSONL index + npz shards (no pickle), schema_version, shard sha256, atomic writes, per-worker shards, rescoring that appends and never overwrites, record types program/edit/session.
   - Tests for each of these.
   - Freeze judge_version. Judge attack audit: the M1.3 cases plus coplanar array overlaps, open frames, zero-thickness flags, sub-sliver parts.
   - No Parquet (D29). ONNX Runtime only as an optional `[runtime]` extra at the spike; check the cp314 wheel. Nothing is installed in the gate venv before checkpoint C.
3. **Nano latency spike** (random weights; can run in parallel with step 4):
   - Trunks 5/10/15M; 48 and 96 part tokens + 64 canvas tokens; batch 1–32; CPU-4; torch fp32 vs ORT fp32/int8.
   - Nano = the largest trunk with ≥ 400 leaf evals/s on CPU-4.
   - int8 is accepted only if it keeps ≥ 98% top-1 agreement with fp32 and the value MAE gap is ≤ .01.
   - The spike also rules on 48 vs 96 tokens.
4. **Generator framework + 4 pilot kinds** (one per family):
   - The writer is a fresh subagent (IR spec, the 7, kind list, tiers, 3 generator presets; no targets/, out/, docs/m1_gate).
   - `gen/grammar.py`: blueprint, roles, attachment by construction, normal form.
   - **STOP B (advisor):** yield ≥ 90% per kind; Blender parity on ≥ 20 programs per kind; contact sheet of 16; feature table; bytes per program.
5. **Action codec `actions_v1`:**
   - `polyzero/model/actions.py` + config + round-trip tests (pilot kinds, the 7, the 45; never H1/H2).
   - **STOP C (advisor).**
6. **All kinds + dataset v0:**
   - ≥ 8 kinds per family, each with yield ≥ 90%; structure shares pooled ≥ the 45's.
   - Contamination filter: drop on normalised cross-IoU ≥ 0.80 against the 45 ∪ H1 ∪ H2 ∪ 7, or on a canonical hash match. Counts per kind only; more than 10% dropped in a kind goes to the advisor.
   - 80k programs, 90/5/5 by seed, plus one held-out kind per family (report-only). Per-part masks; store cap 100 GB.
   - **Scaling rule:** train on 10k/20k/40k/80k; if generator-val loss still drops > 5% from 40k to 80k, grow toward 200k.
   - Duplicate report.
   - H2 coverage flags written by a second fresh subagent (sees only H2 names + the kind list).
7. **PolyBrain v0 (Nano)** on the home GPU, with a CPU inference path:
   - Heads: policy, residual, stop, blueprint, state-value.
   - Checkpoint chosen on generator val + the 7 only.
   - **STOP D:** Fast mean IoU ≥ 0.85 on the generator test split, else an advisor review of inputs/codec; held-out-kind numbers; compute re-check (cloud credits stay for M3 unless the advisor + Arjun decide otherwise).
8. **Policy-guided builder:**
   - Fast = greedy + short refine. Standard = beam of K blockouts + refine, keep the best full-passing result.
   - Eval-count stage budgets + a tri-aware backstop; prefix-consistent runs.
   - Test on the 7: the 2b run replays the b run and score(2b) ≥ score(b).
   - Dev checks: the 45 guard and the 7 floors.
9. **Off the critical path:**
   - **Pipeline contract (Arjun's product plan, 13 Dec):** PolyZero is stage 1 of a workflow: mesh/character → texture → animation, with each stage loaded only when used, driven from Unity through the app's MCP server. The glb export already keeps one node per part with names, the parent hierarchy and pivots.
     - Add in M2: a stage manifest beside every export (PolyIR version, part roles, pivots, palette slots, budget).
     - Add in M2: an engine import smoke test (glb into Godot and Blender now; Unity via glTFast and Unreal via its glTF importer when available): scale, Y-up, hierarchy and pivots survive. Report-only. The bridge is engine-neutral: one MCP server inside the app; engines get glb + manifest through thin per-engine adapters.
     - Add in M2: a stable `build` CLI/API (images in, glb + manifest out). This later becomes the MCP tool. D32 steps 3–5 + the 1/2/4/6-view bench; the character spec on paper (robot/warrior kinds stay static props); the `style` field on paper; the speed backlog (byte-identity A/B). Base 100–150M is report-only if time allows.
10. **Gate:** one run.

**M2 gate (pre-registered; replaces the draft's (a)–(f)):**
- One run on H2 (48 props), native Linux CPU-16 with the GPU hidden, idle.
- One checkpoint, its sha256 in the manifest; no weights in git (D10). CLOCK and attempt rules as D43(6). need(x) = ceil(48x).
- **(a)** Standard reach ≥ baseline reach − 1; ID ≥ 44; no family's reach < its baseline − 2; every output passes all full gates and exports.
- **(b)** Mean wall ≤ 1/3 of the baseline mean (model load excluded and reported); max wall ≤ 600 s.
- **(c)** Standard reach ≥ ablation reach + 2. Ablation = the M1.8 builder's own start with the same refine schedule and the same eval budget.
- **(d)** The 45: mean ≥ M1.8 mean − .005; t1+2 reach ≥ M1.8 − 1; ≤ 3 drops > .03 (with causes), none > .06.
- **(e)** The 7: seeds 0–2 keep their floors.
- **(f)** CPU-4: Standard on the 6 slowest gives no CLOCK and the same reach/ID; Fast on all 48 has its median wall reported against the §4 target.
- **Report-only:** Fast per family; covered vs uncovered kinds; held-out kinds; 1/2/4/6 views.
- pytest green; the advisor gives the PASS/FAIL.

**The draft below is kept for the record; where it differs, the review above wins.**

## Data rules (carried over and extended)
- **Splits:**
  - The 7 examples stay the tuning set.
  - The 45 stay regression and report only.
  - **H1 is spent:** M1.8's one gate run uses it, and it never enters M2 training or tuning.
  - A new held-out set **H2** is frozen before any M2 training. The M2 gate uses it once.
- **Generators are written blind:**
  - The writer is a fresh subagent. It gets the IR spec, the family/kind list, the budget tiers and 3 style YAMLs. It never sees H1, H2, `targets/`, `docs/m1_gate/` or `out/`.
  - A distinctness filter drops any generated program whose normalised cross IoU with a prop of the 45, H1, H2 or the 7 is ≥ 0.80. The filter is code; Claude never looks at the H props.
- **Every generated program passes all hard gates** (Judge) on its true program before it becomes data. The pass rate per kind is reported (generator yield).
- **Stored-data contract (D34 §2):** one record per program:
  - the program in canonical form;
  - the generator kind, seed and version;
  - the render hashes;
  - the **raw Judge measures**;
  - the PolyIR, kernel and Judge versions;
  - the licence (generated = CC0);
  - the split.
- Numbers go in `default.yaml`. Nothing is tuned on H2.

## Task List (in order; each step can stop the milestone)
0. **Flywheel store and versions.**
   - `polyzero/data/store.py`: append-only JSONL index + npz shards; versions as above; rescoring hooks.
   - Tests: write/read round-trip, version mismatch refused, rescore keeps old measures.
1. **Generators, four families** (`polyzero/gen/`):
   - Each family has 8–12 **kinds**:
     - medieval/fantasy: sword, axe, shield, helmet, barrel, chest, torch, cart, banner, throne, potion, anvil;
     - buildings/structures: house, tower, wall segment, gate, windmill, well, bridge, fence, market stall, tent;
     - nature: tree (3 kinds), rock, cactus, crystal, bush, log, mushroom;
     - sci-fi/vehicles: car, truck, tank, drone, spaceship, turret, robot, satellite dish, boat.
   - Each kind is a parametric grammar: blueprint (parts and their roles), then per part a prim + ops (taper, bevel, inset, extrude, array, mirror) and a palette.
   - Budgets cover Tiny to Large (D06: train Tiny–Large first). Tilted parts, open frames, small colour parts and arrays are each present at a share no smaller than in the 45, so the policy sees the hard structures.
   - Per kind: a yield report, a feature table (`bench.target_features`) and a contact sheet of 16 random samples, checked by the advisor.
2. **Dataset v0.**
   - About 20k programs per family (80k in all), split 90/5/5 train/val/test by generator seed.
   - Renders at the Judge views, 128 px, with 1/2/4/6-view masks (D32 hooks; a view mask for the missing views).
   - **Trajectory form:** blueprint first, then part by part in a canonical order (largest volume first, mirror and array as single actions). Each action = (op, selector, parameter bins) + a continuous residual.
   - The canonical order and the action space get their own advisor review: they fix what the policy can express.
3. **Nano latency spike** (D34 §3.4):
   - Measure batched leaf evaluations per second on 4 cores with no GPU, for trunks of about 5, 10 and 15M parameters.
   - Run them in ONNX Runtime with fp32 and int8. ONNX Runtime is a new dependency (MIT, CPU wheels), so it needs D29/D14 sign-off.
   - Pick Nano's size from throughput, not from hope. Base (about 100–150M) trains on the home GPU (D09).
4. **PolyBrain v0, imitation.**
   - Inputs: part tokens cached by the D30 digest (≤ 48), about 64 canvas tokens from a tiny CNN over the renders and the render − target difference, and condition tokens (view mask, budget tier).
   - Heads: policy, residual, value (final Judge score), stop, blueprint.
   - Teacher-forced training on the trajectories, plus a value regression on the Judge scores of perturbed and partial programs.
   - Training runs on the home GPU (ROCm). Evaluation always also runs on CPU.
5. **Policy-guided builder.**
   - Fast mode: policy greedy/beam → refine.
   - Standard: a small policy-prior search over blueprints and parts, then refine.
   - Anytime: more time never gives a worse result, because the best full-passing result so far is kept.
   - The search-only M1.8 builder stays as the fallback and as the M3 baseline.
6. **Multi-view hooks (D32 steps 3–5)** and the rendered 1/2/4/6-view bench.
7. **Character layer spec on paper** (D34 §3.1/§5). Skeleton templates, body loft, limbs, sockets, rig by construction, character gates. No code.
8. **Speed backlog (APPROACHES Q6)**, only where data generation or evaluation is the bottleneck. Each change needs a byte-identity A/B (`scripts/raster_ab.py`).

## Verification (M2 gate, pre-registered before any training; numbers proposed, the advisor sets them)
- **Generators:**
  - yield ≥ 90% gate-pass per kind, reported;
  - every family has ≥ 8 kinds;
  - structure shares ≥ the 45's (tilted, open frame, small colour, arrays);
  - distinctness filter applied, with the drop count reported.
- **H2:**
  - 48 props, 12 per family, tiers 1+2 only, written by a fresh subagent from a list fixed before the generators are written;
  - quotas as H1's (D40(2)) for each family;
  - sha256 manifest; tag `h2-freeze` before any training.
- **The gate**, on H2 tiers 1+2, native Linux, one run, CPU-16 with a CPU-4 rerun of the slowest (as M1.8):
  - (a) **policy + refine (Standard)** reach ≥ the search-only builder's reach on H2 − 1, and identified ≥ need(0.90);
  - (b) **mean wall ≤ 1/3 of the search-only builder** at that quality (the M2 value);
  - (c) **policy-only (Fast, no refine)**: mean IoU reported per family (no bar; tracks learning);
  - (d) the 45: no prop drops > .03 vs M1.8, mean ≥ the M1.8 mean − .005;
  - (e) the 7 examples keep their floors;
  - (f) Nano measured on CPU-4: leaf evaluations per second recorded.
  - The search-only H2 numbers come from one run of the frozen M1.8 builder before M2 training (the H2 baseline, as H1).
- pytest green; the advisor gives the PASS/FAIL.

## Open questions for the advisor
1. Is H2 needed, or can a generator test split plus the 45 carry the gate? Generator props are easier than hand-written ones, so H2 looks needed.
2. The action space and canonical order: the two choices that are hard to change later.
3. ONNX Runtime as a dependency now, or only at the Nano spike?
4. Dataset size: 80k programs as v0. Is that enough for imitation at 5–15M parameters, or should we generate on the fly?
5. Store format: JSONL + npz now, or Parquet/Arrow from the start (new dependency)?
6. Time box: 3–5 weeks; the stop points are suggested at steps 1, 3 and 4.

## Rust timing (Arjun asked 13 Dec: port each module to Rust right after it is written?)
No. Port only the stable, measured hot paths: kernel mesh ops, the rasteriser, the Judge checks (D15).
- Do it **after the M2 gate and before M3 self-play**, earlier than "before M5" in D34 §3.2, because self-play throughput is bound by Judge speed.
- Search, learning and generators stay Python while they change. The network runs in ONNX Runtime, which is already native.
- Every port keeps the numpy oracle (D20 Blender parity) and passes a byte-identity or tolerance A/B like `scripts/raster_ab.py`.
- **Whole-model Rust runtime (Arjun's idea, agreed 13 Dec):** once the design is stable (around v0.1/M5), the shipped app (kernel, renderer, Judge, search, network inference via ONNX Runtime from Rust) becomes one native Rust program: no Python install on users' PCs, much less memory. Training stays Python + PyTorch; weights cross over as ONNX. Not now: the design still changes weekly, and every change would have to be ported and re-verified twice.
- **After completion, self-learning keeps running (Arjun, 13 Dec):**
  - The Rust app does the expensive part of learning: self-play searches plus the Judge, producing data.
  - A small trainer (PyTorch now, possibly Rust later) retrains on that data.
  - The ratchet (frozen PolyBench, never ship worse) decides whether a new brain replaces the old one.
  - Compute: Arjun's PC overnight first. Free cloud GPUs (Colab ~5 h/day, Kaggle) only as checkpointed batch jobs, within their terms.
  - Internet access only for whitelisted, licence-recorded sources (D14).
  - Periodic review by Arjun or Claude of the samples and the Judge (self-play exploits Judge flaws).

## Compute plan (Arjun asked 13 Dec about the AMD Developer Cloud's free ~150 h)
M2 runs on the home PC. The credits stay for M3, as D09 says: they expire about 30 days after activation, and M3 self-play (parallel searches + retraining) is where 150 MI300X hours save the most time.
- M2's bottlenecks are CPU work: writing generators and building, gating and rendering about 80k programs. A cloud GPU node has about 20 vCPU, fewer than the home 5950X's 32 threads.
- M2's networks (5–15M Nano, about 100–150M Base) train in hours on the home GPU.
- Re-check this at the step 4 stop point. If Base training is ever the bottleneck, the advisor and Arjun decide.

## Risks
- **Generator bias:** the policy may learn the generator's style, not the targets'. Mitigations: H2 written separately, the 45 as regression, M3 self-play on real targets.
- **Distribution gap to real assets** (Kenney/Quaternius, D14): these are report-only targets in M2 and become training targets only in M3+ with licences recorded.
- **Compute:** home GPU training plus CPU evaluation; Linux time is scarce. Long runs go overnight.
