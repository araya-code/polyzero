# Advisor review (xhigh), 15 Dec ~03:40 IST: STOP C re-measure verdict + step 6 plan

Q1 STOP C: **APPROVE WITH CHANGES.** Verdict stands: band 328-595 (20 % share, no further leaf round), trunk nano15,
Large not in M2. Checked read-only: driver/verdict unchanged since 492da5c (before the run); HEAD edabd69 = e661e86 +
one DECISIONS line; guards, load .39-.97, 7/7 rc=0, SHA256SUMS OK; identity 0 everywhere; provenance on every spike row;
python row reproduces D50 within 1 % (noise far below nano15's margin); derived row re-derived by hand. Choosing nano10
now (passes p48 and p96) would change the protocol after the result (R1): no.
Required: (1) fill the result cell + APPROACHES line (python row FAIL); (2) declare the Rust-raster contingency (R12):
derived scalar + torch-raster row 1/(1/e2e_python - build_numpy + build_scalar) -> nano10; both lost -> python row, nano5,
FAIL; add as a report-only row in stopc2_verdict.py; (3) 9(v) identity (policy-builder outputs on the 45, scalar vs numpy,
D44(11) rules) at the first usable step-7 checkpoint, before step 8; failure -> nano5 before any step-8 run; (4)
regression rule: later leaf-path changes re-run the chosen p48 spike as a report; nano15 < 328 -> advisor + fix; never
re-choose silently. Step 7: train nano5, nano10, nano15 under one protocol (each a live contingency). Caveats: harness
leaves only, p96 fails, gate (b) mean wall <= 89.4 s is the real arbiter.

Q2 step 6 plan: **APPROVE WITH CHANGES** (writers wait for 6-9):
6. Two writers per family, 6 kinds each; within a family A then B (B's export holds A's merged kinds read-only);
   waves {medieval-A, nature-A}, {buildings-A, scifi-A}, {medieval-B, nature-B}, {buildings-B, scifi-B}; B writes the
   held-out kind with its own seed stream.
7. Grammar frozen for writers; changes between waves (and any post-merge fix) by a fresh isolated subagent, not the
   main session; acceptance: every merged kind's 200-seed report cells keep identical canonical hashes.
8. Isolation: allow-list prompt naming every worktree (polyzero, -m2, -h1, -h2base, -cv, -diag, -jv1, old gen-writer,
   the other writers' dirs); mechanical tool-log audit (every path under the export, every python call with
   PYTHONPATH=export).
9. No H2 coverage-flag subagent before the freeze; instead a mechanical nearest-train-IoU histogram per H2 family from
   the contamination pairs, sealed (sha recorded), opened only at the gate.
10. Contamination = D40 distinctness exactly (heldout.cross both ways, 8 orbit views, res 128, drop >= .80) + canonical
   (NF) hash match; not the training views. Cost: stage A own-rig bit-packed silhouettes + popcount IoU (the ortho rig
   depends only on centre/radius); stage B exact batched path for pairs with A >= .77; calibrate delta .03 on the 45 + 7
   (>= 20k random pairs + all A >= .6; require max |A - exact| <= .015) else exact-only on 2 x CPU-4. High-drop kinds:
   drop the program, never perturb/re-sample/edit the generator to dodge; fill from the next seeds of the same cell
   stream (logged); keep the kind; > 10 % in a kind -> advisor; > 50 % in a cell -> cap at 5 x quota seeds, shortfall
   recorded. Per-kind counts for 45 + 7; only per-family counts for H1 + H2; per-kind H counts sealed (advisor only).
11. Splits by seed residue: s mod 40 -> 0-35 train, 36 val-A, 37 val-B, 38-39 test; both vals in the manifest.
12. Mix: uniform over kinds, then uniform over each kind's budgets; cap plain quotas at the measured number of distinct
   canonical hashes per plain cell (rest to varied); 1k per held-out kind OK.
13. D53 before step 7: canary sets frozen + sha'd (R5), never trained on; NF repairs / is_normal exclusions per kind (R13).
14. Storage: keep >= 40 GB free on / (116 GB free now); measure on 2k first; store id maps + palette + bit-packed sils.
15. No real training before the v0 manifest sha is frozen; 10k/20k/40k/80k = nested stratified subsets of frozen v0;
   GPU debug shakedown on wave-1 data allowed (labelled debug, weights deleted; counts toward 2 x CPU-4).
Optional: scaling curve on nano15 only, nano5/10 at the size it picks; scripted grep of the export for H1/H2 names
(count only); within-cell near-duplicate rates (IoU >= .98) per kind.

**Main session note (recorded):** item 10's "run the H1/H2 part yourself" conflicts with Arjun's binding instruction
("I run H2 scripts myself"; never open targets/h1 or targets/h2). Arjun's rule wins: the script is written so that
Arjun runs the H1/H2 part, and it prints only per-family counts, writing per-kind H counts to a sealed file.
