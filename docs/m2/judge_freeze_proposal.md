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

## Advisor review (14 Dec ~12:50): option B, APPROVE WITH CHANGES
1. Run probe 4 (dilution with larger sinks) first, so v1 closes every hole at once.
2. One measurement change for holes 1–2: in `hidden.measure`, a BARY sample within weld of another shell is contact only if the normals face each other (dot < −cos θ); same-direction = bad. Hole 3: visibility per BARY sample, not per centroid (`visible()`).
3. Acceptance: twin 0 / 0.5 mm, flush_decal, buried_cube_0.61 flip to caught; the 21 caught keep their codes; the 5 controls stay clean; new controls clean (face-to-face stacked boxes, coplanar side-by-side wall segments sharing an edge, ground-coplanar leg bottoms); buried cubes 0.3/0.5/0.7 within ±.02 of analytic; `--rescore` deltas for the 45, the 7, H1; full-gate eval time v1 vs v0 on the 45.
4. **Bars do not move:** ID 44 and the 268.2 s speed reference stay as D45 set them; per-family reach compared to the v0 baseline as pre-registered; the v1-rescored baseline is a reported line only, never a bar. (This replaces the "re-derive the bars" sentence of the recommendation above.)
5. H2 under R7: tag `h2-base-j1` = h2-base + the cherry-picked Judge v1 commit (diff only polyzero/judge, config judge/hidden keys, tests), own worktree, never open targets/h2; a v0 `--rescore` of the H2 rows first (0 field differences, count only), then v1; per-prop rows stay in polyzero-h2base/out; Claude reads only an extended `h2_aggregates.py` (verdict-change counts per family/tier, no names) -> docs/m2/h2_baseline/rescore_j1_summary.txt.
6. Freeze mechanics: `judge.version` in config, stamped on gate/rescore/store rows; a test pins the sha of polyzero/judge/*.py + the judge config section to the version; the M2 gate refuses mixed versions.
7. Land v1 before STOP B if possible, else re-measure STOP B yield under v1 before step 6. The writer was told (no H2 content): no coincident or flush-coplanar cross-part faces, grammar assert.
8. Needs Arjun: sign-off on judge v1, on the frozen-bar rule (4), and on the H2 rescore as a D45 amendment (rescore only, aggregates only).
