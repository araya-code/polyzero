# Q: D60 sealed driver: topup loop stalls (rehearsal A) — 21 Dec 10:20, Opus

Evidence (scratch rehearsal A, fake held folders = whole cells of cottage/treasure_chest/pine_tree/hover_car; real targets unused):
pass 1..10 held drops 2801, 2276, 1837, 1223, 470, 349, 256, 200, 156, 119; pass 15..20: 30, 25, 17, 9, 5, 2;
pass 21..27: new_rows 2, new_ok 2, held_drops 2 (pass 27: 1). ~6 min per pass now (fixed overhead: topup start + seen + held ref load).
Rehearsal B (light fake held) ran S0-S7, I1-I7 PASS, allowlisted stdout (docs/m2/step6/candidates_v0_result.md).

Cause: pinned topup (build_dataset_v0.py stream()) appends rows only up to the cell's deficit, so a cell whose programs nearly all match
a held ref gains ~deficit rows per pass and reaches its 5 x quota seed cap only after cap/deficit passes. scripts/dataset_v0_sealed.py
then hits MAX_PASSES=40 -> "check I5 FAIL" -> Arjun's hours of run end with nothing published. I4 also requires a short cell to have
>= 5 x quota seeds, so simply stopping the loop would fail I4. I killed A at pass 28 (it would have failed at 40).
Real held kinds (branching_coral, hourglass, lunar_lander, oil_derrick) differ from all train kinds, so near-100 % drop cells are unlikely,
but one would waste a run that only Arjun can start. Builder is pinned (code shas) and must not change; the driver is not pinned.

Options:
A. Stall stop: loop ends when drops == 0 (as now) OR at MAX_PASSES (keep 40). At the max, every appended ok row has already had its
   seen + held verdict (each pass checks its batch), so coverage I1 holds; cells below quota and below cap are recorded in the manifest
   shortfall with reason "loop_max" and I4 accepts them only in that case (count < quota, all their rows checked). stdout adds one allowlisted
   line `loop stopped at max passes: yes|no`. short_cells count stays the only per-cell signal (already allowed).
B. Same as A but MAX_PASSES 25 (worst case tail ~1.5 h shorter).
C. Raise MAX_PASSES to run until every cell reaches its cap (could be hundreds of passes, days).
D. Leave as is: a stall FAILs and Arjun reruns after a ruling.
Recommendation: A (40 keeps the registered number; shortfall at the max is a few rows per cell, recorded, not hidden).
Also add `--max-passes N` (default 40) for rehearsals only, so the stall path can be rehearsed in < 1 h. Worker: Codex sol medium, tests mutation-checked.
