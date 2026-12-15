---
name: seed-ai-adoptions
description: Arjun's Seed AI spec (14 Dec) — which ideas PolyZero adopts and which it rejects; he delegated the choice to Claude
metadata:
  type: project
---

Arjun shared "Seed AI Architecture Spec v0.2" (14 Dec 2026) and told Claude to take whatever is best, long term.

**Adopted:** automatic judge canaries in every training/self-play run; correction log (AI program -> user-edited program) from the first app version; Concept Cards as part-recipe JSON for text prompts; regression gate + undo for every model update; personal style add-on from user corrections (preference pairs) after v0.1; value-head calibration measured.
**Rejected:** big LLM/diffusion core brain (kills search speed), Mamba/RWKV, LoRA seeds + router (model is ~5M params), on-PC sleep training, 2-bit/SVD reawakening, 3-layer memory/vectors, question-asking driller, curiosity/truth rewards, Wikipedia packs, 2D art.

**Why:** PolyZero wins by being a small fast specialist with search (beats big generalists in one niche, on low-end PCs); see [[north-star-goal]], [[low-end-pc-goal]].
**How to apply:** recorded as a DECISIONS entry (D53) with strict quality rules; bring each adopted item in at its stage, not earlier.
