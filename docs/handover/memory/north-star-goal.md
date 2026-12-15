---
name: north-star-goal
description: "PolyZero's mission — the best untextured low-poly 3D model maker in the world, hard to beat in that one niche, running locally on any PC"
metadata:
  node_type: memory
  type: project
  originSessionId: 18ef6809-41b4-49f9-8765-8bfffe4f1315
  modified: 2026-12-10T08:58:39.576Z
---

PolyZero's mission (Arjun, restated 2026-12-10; first set 2026-12-09): build the best model in one narrow niche — **untextured, flat-coloured, low-poly 3D objects** — better than Claude and better than any model on the market (Meshy, Tripo, etc.) at that niche, so nobody can beat it easily there. It must run **locally on any PC**, including weak/no-GPU machines ([[low-end-pc-goal]]). Inputs: text, one image, or 1/2/4/6 views (D32).

This is a shared plan: the design (AlphaZero-style search + self-play, PolyIR, Judge gates) was Claude's own proposal and Claude committed to it. Arjun was upset when a new session seemed to have forgotten it.

**Why:** narrow focus is how a small local model can beat big general ones; the niche is the product.

**How to apply:** judge every design choice by "does this make PolyZero's low-poly untextured output better, or keep it running on any PC?"; don't drift into textures, realism, organic/high-poly or cloud-only paths before the niche is won; benchmark against market tools (D12 PolyBench baseline); remind Arjun of this goal when he asks what we're building.
