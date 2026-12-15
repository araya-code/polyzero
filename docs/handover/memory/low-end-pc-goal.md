---
name: low-end-pc-goal
description: "PolyZero's product goal is that anyone (e.g. a student) can make 3D models on a low-end PC with a weak or no GPU"
metadata:
  node_type: memory
  type: project
  originSessionId: c192b0aa-b2bf-4cab-bf47-504b7ef8dfb7
  modified: 2026-12-09T16:12:53.448Z
---

Arjun's goal (stated 2026-12-09): PolyZero must run on low-end PCs with weak or no graphics card, so anyone can make low-poly 3D models.

**Why:** accessibility is the point of the project, not peak quality on a big GPU.

**How to apply:** prefer light, pure-Python/numpy dependencies; every GPU path needs a CPU path; measure speed on CPU too before calling something fast; flag any design that needs a big GPU. Recorded as D29 in docs/DECISIONS.md.
