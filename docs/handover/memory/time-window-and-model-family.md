---
name: time-window-and-model-family
description: "Arjun has ~3–5 months (last college semester, paying for Claude himself) before a job; later plan = a family of niche models + an app to publish them"
metadata:
  node_type: memory
  type: project
  originSessionId: f0824060-20ae-49a0-a69e-e684e1dc2445
  modified: 2026-12-11T11:27:29.780Z
---

Arjun (2026-12-11):
- **Time window:** this is his last semester; he has roughly 3–5 months (to ~Apr–May 2027) before he must take a job and will have little free time. He pays for Claude himself (~₹2000/month, a lot for a student with no job) specifically to finish PolyZero. He will earn from his own small game, not from PolyZero.
- **Later plan (after M3, not now):** a family of narrow models, each the best in its niche: mesh (PolyZero), then texture, then animation, then coding, all designed by Claude. Plus an app/"AI store" where anyone can build and publish their own niche model with Claude's help.
- He asked whether the other models could run in parallel now. Claude's advice (11 Dec): no; finish PolyZero to a usable v0.1 inside the window first, because several half-built models leave no legacy. A paper design for the next model is cheap and fine later.

**Why:** the deadline is real and his budget is small; [[why-polyzero-matters]] is the reason he spends it.

**How to apply:** prioritise steps that move PolyZero toward a working, shippable v0.1 within the window; keep sessions efficient (one milestone step per session, no wasted runs); keep docs good enough that cheaper models or a later Claude can continue if he has to pause. Don't start texture/animation/coding models before PolyZero's M3, and say so if asked.

**13 Dec 2026 refinement:** the product = one core app (PolyZero, Rust after completion) + downloadable niche plugins (texture model, low-poly animation model, …), each built Python-first then ported to Rust, all sharing the core. Claude's senior advice: share one Rust core library and PolyIR as the common format; plugins as separate processes or WASM talking PolyIR/glb (Rust has no stable plugin ABI); fix the plugin interface around v0.1 so plugins don't break; build them in order, after PolyZero v0.1.
**Full vision (Arjun, 13 Dec):** order = low-poly mesh (PolyZero) → characters → texture → low-poly animation. Then a Rust "AI app" where small niche-model makers publish models that challenge big ones in their niche; one official bridge MCP server inside the app, engine-neutral (Unity, Unreal, Godot, Blender, any software), so a user can say "put this model in, animate it" and files flow in automatically; stages run as a workflow (mesh → texture → animation), each loaded only when needed. PolyZero's job toward this: PolyIR + glb with named parts/pivots/hierarchy (already true), a stage manifest, a stable build CLI/API (future MCP tool).
