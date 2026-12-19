# After M2: worlds, characters, animation (plan, 19 Dec 2026, Claude Opus 5.5 with Arjun)

Nothing here starts before the M2 gate. It records a decision so later models do not reopen it.

## Decision: the model keeps speaking PolyIR, not C++ (Arjun asked 19 Dec)
Arjun asked whether the model should write C++ that builds models, worlds and characters. Answer: no, for the model's
output; yes, for the engine's speed.
- PolyIR is already code: one line per part, editable part by part, built by our own kernel without Blender.
- A free C++ output would make the action space huge (more data, a bigger model, no low-end PCs), could not be checked
  exactly by the Judge, would need compiling and running AI-written code on the user's PC (slow, unsafe), and would throw
  away M2 (52 generators, Judge, codec, training).
- Speed comes from native code inside the engine: Rust (native/, the raster is already there), ported module by module
  after v0.1 with byte-identity tests (R2). C++ would give the same speed; one native language only.

## The path: grow PolyIR in versions, each one checkable by a Judge
| Stage | What PolyIR gains | Checked by | Spec |
|---|---|---|---|
| M2 (now) | props: parts, ops, pose, palette | judge v1 | done |
| Characters (Track C, after M3) | `kind: character`, `skeleton`, `body`, parts with `attach` to bones; rig by construction | judge.character v0 | docs/m2/character_layer_v0.md |
| Animation (C-c) | keyframed bone rotations as clips (idle, walk, attack ...) | rig sanity + foot contact / self-overlap per frame | character_layer_v0.md §6 |
| Worlds / scenes | `scene` program: placed prop and character programs (instance, transform, seed), ground and paths | scene gates: no overlaps, everything grounded, budget per scene | to write when characters work |
| Engines | glb + stage manifest; thin adapters for Unity, Godot, Unreal, Blender | import smoke tests (scale, Y-up, hierarchy, pivots) | M2 plan step 9 |

Rules for every stage: a new version never changes earlier scores; every new field has a fixed, small value table
(as actions_v1), so the policy picks from lists instead of writing free text; held-out sets are frozen before training.

## Editing without rebuilding the whole model
Already true: a change to one PolyIR line rebuilds only what depends on it. Later, the app's MCP server offers edit
tools ("make the roof taller", "add a door") that the policy turns into line changes, checked by the Judge.
