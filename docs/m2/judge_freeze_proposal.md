# judge_version freeze: proposal for the advisor + Arjun (14 Dec 2026; nothing applied)

M2 plan step 2 says "Freeze judge_version" and the Judge attack audit (docs/m2/judge_audit_v0.md, 13 Dec) left "checkpoint C decides which holes to close". Checkpoint C (D44(12)) passed M1.8 but recorded no decision on the holes, and no `judge_version` exists in the code or config yet. This has to be settled **before dataset v0 (step 6)**, because policy data scored by a Judge with known holes teaches the policy the holes. It does not block step 4: the pilot generators' yield uses the current full gates, and the yield can be re-measured cheaply after any Judge change.

## The open holes (from the audit)
1. **Twin part within weld (≤ 1 mm):** counts as honest contact, hidden area 0.
2. **Flush decal:** a plate sunk coplanar with its host's top passes (shell .559 < .60); it z-fights in any render.
3. **Centroid visibility:** a part ~61 % buried measures .167 hidden, because visibility is decided per triangle centroid; the 60 % hidden_part limit under-counts on coarse meshes.
4. (Probe, not a hole yet) the dilution cases never tested the 10 % hidden_area limit; redo with larger sinks.

## Options
- **A. Freeze judge v1 = the M1.8 Judge as-is.** Holes documented; generators are written not to produce them (grammar asserts), and the policy's outputs are audited for them at STOP D. Cheapest; the H2 baseline and the M2 gate stay on one Judge. Risk: the policy finds holes 1–2 (silhouette-neutral or IoU-positive parts), and only the audit catches it.
- **B. Close holes 1–3 as judge v1 before dataset v0.** Each fix is a new hard-gate rule (1, 2) or a measurement change (3: BARY sampling, as the weld test already does). Then: rescore the 45, the 7, H1 and the H2 baseline rows with v1 (H2 through `h2_aggregates.py` only, D45 R7), and the M2 gate compares policy vs baseline under the same v1. Any baseline verdict that changes is recorded, not hidden. Cost: Judge work + an advisor review + one rescore pass (no rebuilds: `--rescore` scores saved programs).
- **C. Mixed:** close 3 (a measurement bug, not a policy) in v1, and add 1–2 as **dataset filters** (reject training programs with coincident or coplanar cross-part faces) without changing the gate Judge.

## Recommendation (Claude)
**B**, because M2 trains the policy against this Judge and holes 1–2 are exactly what a learner finds. Rescoring with `--rescore` is cheap and keeps policy and baseline on one Judge. If the rescore changes the H2 baseline's reach/ID, the pre-registered bars (ID ≥ 44, (b) speed) are re-derived from the rescored baseline by the same formulas, and recorded before any policy result exists.

## Needs
- Advisor: which option, and the acceptance tests for each fix (the audit cases flip to caught; the 21 caught + 5 controls unchanged; the 45/7/H1 rescore deltas listed).
- Arjun: sign-off, because B changes the Judge after the M1.8 gate (any Judge change is a new judge_version, advisor + Arjun).
