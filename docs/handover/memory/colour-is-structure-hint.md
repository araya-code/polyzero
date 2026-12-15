---
name: colour-is-structure-hint
description: "PolyZero is a geometry model; texturing is a separate later model; colour is used only as a part-boundary hint, colour score is report-only"
metadata:
  node_type: memory
  type: project
  originSessionId: 922e2708-470d-461b-9808-99ead4123c71
  modified: 2026-12-12T04:11:45.251Z
---

Arjun decided (12 Dec 2026): PolyZero makes low-poly geometry (objects, animals, creatures); texturing will be a separate model later. Colour in the input renders is used only as a hint for where parts begin and end (e.g. barrel hoops), and the Judge keeps a colour-based split only when it builds a better model. The per-colour IoU (cIoU) is **report-only** in the M1.8 gate, not a pass condition.

**Why:** gating on colour could fail a milestone for something outside the model's job.
**How to apply:** don't spend effort on colour fidelity for its own sake; judge colour work by whether it improves parts/shape. Fits [[north-star-goal]] and the model family in [[time-window-and-model-family]]. See also [[try-other-approaches]].
