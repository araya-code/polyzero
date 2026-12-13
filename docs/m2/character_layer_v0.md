# Character layer v0: spec on paper (M2 step 7; D34 §3.1, §3.3, §3.7, §5)

**Status:** DRAFT v0.1, 13 Dec 2026; advisor APPROVE WITH CHANGES (13 Dec, applied below). Nothing here is code. Track C builds it after the
M3 pass (C-a → C-e); M2 only fixes the language so that the props work (generators, actions_v1, store, Judge) does not
paint characters into a corner. Numbers are proposals; they go to `default.yaml` when Track C starts.

## 0. What M2 must keep open (the only constraints on M2 code)
1. **PolyIR stays one language.** A character is a `Program` with `kind: character` and two new top-level blocks,
   `skeleton` and `body`; rigid parts stay ordinary `parts` with an `attach` binding. `polyir_version` 2 adds them;
   version-1 programs load unchanged. **The validator must accept versions 1 and 2** (today it wants an exact match,
   `ir/validator.py`), the canonical hash includes the version, and the top-level keys `kind` and `style` (D35) are
   reserved now.
2. **actions_v1 reserves token types** `BONE`, `RING`, `LIMB`, `MEMBRANE`, `ATTACH` (no bins yet), so the policy's
   token-type head and the store schema do not change shape when Track C starts. PART/PRIM/OP stay as they are.
   The welded body is **tokenised as its rings and bones**, not as one D30 part token. PolyBrain keeps **spare
   token-kind slots** and its **pointer ranges over entities** (parts now, bones later: `attach` targets a bone).
3. **The store's program record** gets an optional `rig` array group (per-vertex bone ids + weights, uint8/uint16)
   under the same record id; schema_version bumps then, the reader refuses unknown versions (already the rule).
4. **Judge versions:** character gates are a separate `judge.character` version; prop scores never change because of
   them (the rescoring rule covers the rest).
5. **Budget tiers gain bones** (below). The prop tiers' tris/parts numbers do not change.

## 1. Skeleton (`skeleton:`)
```yaml
skeleton:
  template: biped            # biped | quadruped | winged_biped | winged_quadruped | serpent | multileg | custom
  legs: 2                    # multileg only: 4..12, paired
  bones:                     # only overrides; everything else comes from the template's rest values
    spine:      {length: 0.32}
    upper_arm_l: {length: 0.26, rest: [0, 0, -70]}  # degrees, parent frame
    tail_*:     {count: 6, taper: 0.8}               # chains: count + length taper
  pose: {}                   # bone -> euler degrees; search-time only (fits posed images); output is rest pose
```
- **Templates** are data files (`polyzero/char/templates/*.yaml`, versioned like kinds_v1) with: bone tree, standard
  names, rest lengths as fractions of height, rest angles, joint limits (per-axis min/max degrees, used by the gates
  and by pose fitting), socket list, clip set.
- **Standard names:** the biped uses the Unity Humanoid set (hips, spine, chest, upper_chest, neck, head,
  shoulder_l/r, upper_arm_l/r, lower_arm_l/r, hand_l/r, upper_leg_l/r, lower_leg_l/r, foot_l/r, toes_l/r) plus
  twist bones `upper_arm_twist_l/r`, `lower_arm_twist_l/r`, `upper_leg_twist_l/r`; a mapping table to the Unreal
  mannequin names ships with the template. Quadrupeds/creatures use template-local names with a documented map.
- **Mirror:** `_l`/`_r` pairs are symmetric by default: an override on `_l` applies to `_r` mirrored, unless `_r`
  has its own. Asymmetry is explicit.
- **Continuous parameters** (what search and the policy move): bone lengths, rest angles inside joint limits, chain
  count (integer) and taper. Pose is a separate, search-only parameter set.

## 2. Body (`body:`)
```yaml
body:
  chain: [hips, spine, chest, upper_chest, neck, head]   # the spine the loft follows
  rings:                     # one ring per listed position; t in [0,1] along the bone it names
    - {at: hips, t: 0.0, sides: 6, width: 0.30, depth: 0.20}
    - {at: chest, t: 0.5, sides: 6, width: 0.34, depth: 0.22, socket: [shoulder_l, shoulder_r]}
    - {at: neck, t: 0.3, sides: 6, width: 0.10, depth: 0.10, socket: neck}
  cap: {start: flat, end: point}     # flat | point | round(segments)
```
- A loft of n-gon rings (4–8 sides; one `sides` per body so faces stay quads), each ring perpendicular to the chain
  tangent, sized by width × depth (an ellipse sampled at `sides` points, rotated so a vertex sits on the
  mid-sagittal plane: keeps L/R symmetry exact).
- **Sockets** are named ring faces: a ring with `socket: shoulder_l` reserves the face (or face pair) nearest the
  socket bone's head for a limb. Hip sockets sit on the bottom ring's side faces.
- Serpents and tails are bodies too: `chain: [tail_*]` with per-ring sizes from a two-value taper.

## 3. Limb (`limb:`), membrane, attach
```yaml
limbs:
  - {socket: shoulder_l, chain: [upper_arm_l, lower_arm_l, hand_l], profile: [0.09, 0.07, 0.05], loops: auto}
  - {socket: hip_l, chain: [upper_leg_l, lower_leg_l, foot_l], profile: [0.12, 0.09, 0.07], foot: block}
membranes:
  - {chains: [[wing_1_l], [wing_2_l], [wing_3_l]], root: shoulder_l, sag: 0.1, thickness: 0.01}
parts:
  - {name: helmet, ops: [...], attach: {bone: head}}               # rigid
  - {name: pauldron, ops: [...], attach: {bones: [upper_arm_l, shoulder_l], blend: 0.5}}  # two-bone armour
```
- **Limb = box-modelling extrusion** of the socket face along each bone of the chain: one extrusion per bone, with
  the cross-section scaled to `profile[i]` and rotated to the bone direction. **Joint loops:** at every joint two
  extra edge loops at ±`joint_band` (default 0.15 × the shorter bone) so the joint bends without collapse; `loops:
  auto` = that rule, an integer = more loops. Ends: `hand: mitten | block | point`, `foot: block | point | hoof`.
- **One welded shell:** body + limbs are one manifold mesh by construction (extrusion never duplicates vertices), so
  the existing hidden (D27), shell-overlap (D23), sliver and topology gates apply unchanged. A limb whose extrusion
  self-intersects at rest is a build failure, not a gate warning.
- **Membrane:** a two-sided thin solid (thickness ≥ 2 × weld, sliver rule) spanning consecutive chains, its free
  edge sagging by `sag`; welded to the body at `root`.
- **Attach:** rigid parts keep the prop ops (prim … pose) and bind to one bone (weight 1) or two bones (linear blend
  along the part's long axis). Attached parts are separate shells: they must touch the body (floating gate) and are
  never inside it (hidden gate).

## 4. Rig by construction
- **Provenance:** every vertex the kernel creates records `(bone, t)` = the bone whose extrusion or ring made it and
  its position along that bone. Ring vertices take the ring's bone. This is exact, cheap and deterministic.
- **Weights from provenance:** a vertex at `t` inside a joint band blends parent/child bones linearly across the band
  (smoothstep); elsewhere weight 1 on its own bone. Then:
  - heat-diffusion smoothing (cotangent Laplacian, 10 iterations, fixed boundary outside the band) only inside the
    shoulder/armpit and hip/crotch bands, where linear blends fail;
  - membranes: weights blended between the two nearest chains by barycentric position;
  - twist bones: lower_arm weight split along the bone (0 → 0.5 twist at the wrist) to stop candy-wrapper wrists;
  - post-build `move_verts` keeps provenance; `mirror` swaps `_l`/`_r`;
  - normalise, keep the 4 largest influences, quantise to 1/255.
- **Bone budgets** (extend D06 tiers; game-engine friendly):

  | tier   | bones max | influences | typical            |
  |--------|-----------|------------|--------------------|
  | tiny   | 24        | 2          | slime, snake       |
  | small  | 40        | 4          | humanoid (Humanoid set + twists = 28) |
  | medium | 64        | 4          | quadruped, winged  |
  | large  | 96        | 4          | dragon, multileg   |
  | huge   | 128       | 4          | centipede, hydra   |

## 5. Character gates (judge.character v0)
Run in rest pose (all prop gates) and through the template's clip set at 8 sampled frames per clip:
1. **Clip self-intersection with a volume tolerance:** intersecting volume / body volume ≤ 1 % per frame (LBS always
   clips a little at extremes) **and, per member pair, ≤ 10 % of the smaller member's volume** (so a hand cannot pass
   through the torso). Measured by voxelising both sides of each crossing pair at 128³: **full check only** (never in
   the search's inner loop), with a stated CPU-4 time budget per character set when C-c starts.
2. **Joint volume:** volume of the joint band in any frame ≥ 70 % of rest (catches candy-wrapper and collapse);
   twist bands get the same rule.
3. **Edge loops at bending joints:** every joint with a limit range > 30° has ≥ 2 loops inside its band.
4. **Silhouette at game distance:** at 64 px height in the rest pose, every limb keeps a visible share of its own
   pixels, counted per limb in the id-buffer (not by connected components): **front view for L/R pairs, side view
   for front/hind limbs** (L/R limbs always overlap in side view).
5. **Rig sanity:** every vertex has 1 up to the tier's influence limit (2 for tiny, else 4) weights summing to 1
   (±1/255), every bone in the budget, no orphan bones,
   standard names present for the template.
Foot contact is not a gate: the IK gait generator guarantees it.

## 6. Animation (C-c, listed for completeness)
Template clip sets (idle, walk, run, jump, attack, death) as keyframed bone rotations scaled by limb lengths;
procedural IK gaits for any leg count (phase offsets 1/n per pair, tripod for 6 legs); retargeting by standard names;
glb export with armature, skin (≤ 4 influences) and clips. Clips with a licence record only (D14).

## 7. Kernel and parity plan (C-a)
- New kernel module `polyzero/char/`: templates, skeleton solve (rest frames from lengths/angles), loft, limb
  extrusion, membrane, provenance → weights. Pure numpy like the prop kernel; the Rust move follows the same rule.
- Blender parity: geometry identical (faces equal, vertices ≤ 1e-4 m, as for props) **and** armature (bone heads/tails
  ≤ 1e-4 m), weights (max abs diff ≤ 1/255), glb skin round trip through Blender 4.5.
- Tests: symmetric templates give exactly mirrored meshes; extrusion keeps one manifold shell; provenance covers every
  vertex; budgets refuse; the five gates each have a passing and a failing hand-made case (as test_checks does for props).

## 8. The C-b kill gate (from D34 §5, made concrete)
- Held-out set: Quaternius + Kenney CC0 characters (rest pose, ≤ 5k tris), **selected** (not written) by a fresh
  subagent and **pinned by sha256** like D26 into `targets/c1`; Claude sees only aggregates (the H2 rule).
- Pass: search-only rebuild IoU ≥ T_c on ≥ 60 % with all gates passing; T_c = max(0.80, max cross-IoU + 0.05).
  Baseline: Meshy/Tripo auto-rigged humanoids scored by the same Judge (report), after a D14 terms check of their
  output licences.
- Fail = redesign the character layer (loft + extrusion) before C-c.

## 9. Open questions for the advisor
1. Ring cross-sections: fixed `sides` per body (simple, all quads) vs per-ring sides with triangle fans at changes.
2. Hands: mittens only in v0 (low-poly norm), fingers as a later `limb` on a hand socket?
3. Is 1 % clip volume the right tolerance, or per-joint tolerances?
4. Should clothing (skirts, capes) be a v0 op (`drape` = offset shell with copied weights) or wait for C-d?
5. Pose fitting for posed images: search over `pose` with joint limits only, or a learned pose prior later?
