# M2 step 4 — generator framework + 4 pilot kinds: writer brief (draft for the advisor, 14 Dec; nothing started)

Per the M2 plan (step 4, D45 R7) the code is written by a **fresh subagent** that has not seen the eval sets. Main Claude reviews its output, then the advisor runs STOP B. This brief is the writer's whole context.

## Starts only when
- The H2 baseline has finished and is recorded (aggregates only), as "H2 baseline before any generator code" requires.
- The advisor has approved this brief.

## The writer may read
- The PolyIR spec: `docs/IMPLEMENTATION.md` §2 ("PolyIR (the modelling language)" + "PolyIR v1 rules").
- `polyzero/ir/`, `polyzero/kernel/`, `polyzero/judge/` (the API only; it changes none of them).
- `polyzero/model/normal_form.py`, `polyzero/model/actions.py` (the relaxed normal form + codec draft the programs must fit).
- `polyzero/configs/default.yaml` (budget tiers, judge, kernel).
- **The 7** `examples/*.yaml`.
- **`docs/m2/kinds_v1.yaml`**, frozen (sha256 91dd7bcd…); it may not edit it.
- The style rules of the 7 (flat colour, low poly, no textures).

## The writer may never read or list
`targets/` (45, H1, H2), `out/`, `docs/m1_gate/`, `docs/m1_8/`, `docs/DECISIONS.md`, `docs/M2_PLAN_DRAFT.md`, `docs/HANDOFF.md`, or any contact sheet or result row. This rule goes in its prompt, and a review checks it afterwards.

## Pilot kinds (one per family; together they cover every structure tag)
| family | kind | budgets | tags covered |
|---|---|---|---|
| medieval_fantasy | treasure_chest | tiny, small | array, tilted (lid), hierarchy |
| buildings_structures | fence_section | tiny, small | array, thin, open_frame |
| nature | pine_tree | tiny, small | axisym, hierarchy |
| scifi_vehicles | rocket | tiny, small, medium | array (radial fins), tilted, thin, axisym, hierarchy |

## Deliverables
1. **`polyzero/gen/grammar.py`:**
   - A blueprint is a list of parts, each with a role, a parent and an attachment rule. Attachment is guaranteed by construction (snap to the parent's face or edge; no floating parts).
   - Output is emitted in the relaxed normal form: prim, then pre xform, then details, then array, then mirror op, then pose.
   - A palette of 3–6 flat colours, plus a deterministic RNG (`numpy.random.Generator` from a seed).
   - Budget tiers: tris and part caps from config.
2. **`polyzero/gen/kinds/<kind>.py`** for the 4 pilots: `sample(rng, budget, preset) -> Program`, with parameter ranges from the kind's description.
3. **Three generator presets:**
   - `plain`: canonical proportions;
   - `varied`: full parameter ranges;
   - `hard`: tilts, open frames, thin parts and small colour parts at or above the 45's shares (quotas from `features.quotas`).
4. **`polyzero/gen/report.py`:** per kind, yield over N = 200 seeds. A sample counts only if it builds, passes every full Judge gate and fits the codec round trip.
   - It also writes the feature table (`bench.target_features`), a contact sheet of 16 random samples and bytes per program.
5. **Tests (`tests/test_gen.py`):**
   - Same seed gives the same canonical hash.
   - Every pilot kind × budget × preset reaches yield ≥ 90 % on 50 seeds.
   - Codec round trip at IoU 1.000.
   - Blender parity on ≥ 20 programs per kind (the test_blender pattern: glb node names and transforms, kernel vs Blender tris).
   - No part floats.

## STOP B (advisor): checks to show
- Yield ≥ 90 % per kind.
- Blender parity ≥ 20 per kind.
- Contact sheet of 16 per kind.
- Feature table vs the 45's shares.
- Bytes per program.
- Generator speed (programs/s, CPU-4).
- Confirmation that the writer never read a forbidden path.

## Questions for the advisor
1. Are the 4 pilots right? rocket is the only kind with a medium budget among them.
2. Are the preset names and their meaning right? The plan says "3 generator presets" without defining them.
3. Does yield also require the codec round trip at bins-only precision, or with residuals (the plan's codec keeps the residual head)? This draft asks for the round trip with residuals.
