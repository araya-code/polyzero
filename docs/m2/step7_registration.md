# Step-7 registration (D58): the rules of the real training runs
Written 16 Dec 2026 by Claude Opus 5.5 (senior, FINAL), before the v0 manifest exists and before any real training.
Facts were collected by Codex (gpt-6.1-terra). Numbers that depend on the frozen data are given as a formula; the values and
SHAs are filled into the table at the end before the first run, and nothing else changes after a result (R1).

1. **Runs, in this order.** nano15 on all train programs → value head → STOP D; nano15 on half of them; nano10 and nano5 on all
   (before step 8). Optional, report only: nano15 on 1/4 and 1/8. Seed 0 each.
2. **Settings.** AdamW (0.9, 0.95), lr 3e-4, weight decay 0.05 (not on norms, biases, embeddings), clip 1, batch 256. Schedule as in
   the code: a linear warm-up over the first 2 % of the steps times one cosine over all steps (this replaces "1,000 steps" of the plan).
   Evaluation always in fp32 on the training device (bughunt ruling, replaces "CPU-4"; STOP D itself stays fp32 CPU-4).
3. **bf16 or fp32.** After the manifest freeze: 2,000 steps of nano15 in each (its own run, S = 512,000), same seed, weights deleted. bf16 only if val-A NLL is within
   1 % (relative) and there is no NaN; else fp32. One dtype for all runs.
4. **Policy budget S** (samples, the same for every preset and subset) = min(20 × P, 0.95 × (43,200 s − 51 × e) × r), rounded down to a
   multiple of 256,000. P = train positions of the full store; r = training-only samples/s and e = mean (wall_s − train_s) per evaluation,
   both from the nano15 run of point 3 in the chosen dtype with the final loader (point-3 runs happen only after the D58a loader merge).
   (Amended D58a, 22 Dec, FINAL, before the manifest freeze and before any real-data result: the rehearsal showed ~140 s per evaluation,
   so the old 0.9 did not pay for 51 evaluations.) Box 12 h, hard stop at 13.2 h with the best checkpoint so far, recorded as an overrun.
5. **Selection.** Evaluate every max(1, steps // 50) steps and at the end; stop when there is no improvement for max(1, int(0.15 × steps))
   steps. The checkpoint is the one with the lowest full val-A policy NLL per token; an exact tie keeps the earlier one. Val-A Fast IoU and
   the 7 are reported only. Val-B, test, the 45, H1 and H2 never choose anything.
6. **Scaling.** Subsets are fractions of the train split as frozen: floor(N/2), floor(N/4), floor(N/8), by the nested `program_subset`
   order; the count and the id-list SHA are logged. (L_half − L_all) / L_half > 5 % → advisor about growing the data; this is a
   trigger, not a gate.
7. **Value labels.** `scripts/value_labels.py` as merged: up to 8 positions per program, 2 siblings of the same type plus the structural
   ones (early POSE, early END); label = Judge v1 shape score of the whole perturbed program, gates off; a legal child whose program
   fails to build = 0; illegal, unshowable or missing children are not trained, only counted by reason; expert = 1. A program below the
   triangle floor of its tier keeps its shape score (the value head learns shape, not budget). Sibling draws use the frozen STOP C
   histogram (sha256 d3e64fd39dd05b89425c96bd24acc786462a65c8304689d5b022def9e44deb29): marginal field counts of four pilot kinds, some from
   seeds that are now val or test; it carries no program. Box 10 h on up to 14 processes (replaces 3 h on CPU-16; measured cost is about
   3 s per program and process). If the first 500 programs predict more: 1 sibling of the same type instead of 2. No other fallback.
8. **Value head.** Frozen policy trunk, MSE, fp32, batch 256, same lr, schedule, cadence and patience. Budget = 10 × the train children,
   rounded down to a multiple of 25,600, box 6 h, hard stop at 6.6 h (budget = min of that and
   0.9 × 21,600 s × the rate of a 1,000-step probe whose weights are deleted, fixed before the run). Selection: lowest full val-A MSE, earlier on a tie. Reported: MAE,
   10-bin reliability, sibling Spearman and top-1 per class.
9. **Skipped programs.** Only the value store may miss val-A programs: each listed with its reason, at most 1.00 % of the val-A programs.
   More, or one that is not listed → stop, repair, build again. The policy store must be complete.
10. **Canaries.** Blocking at launch, resume and end; one background check every 30 min, collected at the next evaluation or timed
    checkpoint; a miss stops the run (exit 4). Labels and STOP D check before and after; a miss voids their output.
    Two different words: *certified* = `usable: true` (the final canary check passed); *9(v)-usable* = greedy builds ≥ 40 of the 45
    AND val-A Fast IoU ≥ .5. The 9(v) number decides only whether the identity run starts; it selects nothing.
11. **Split.** Seed % 40: 0–35 train, 36 val-A, 37 val-B, 38–39 test; held-out kinds are their own split whatever the seed. The frozen
    manifest is checked once by an independent script for this rule. Step-7 stores hold train and val-A only (`--splits` given explicitly).
12. **STOP D.** Bar: mean ≥ .85, unrounded, failures = 0, setup as in advisor review point 14. Its JSON (the 10 fields `scripts/stop_d.py`
    reads) is committed after the checkpoint is selected and certified, with a FINAL ruling, before the look. One look. After a FAIL: one
    inputs/codec fix round of at most 2 days with a new registration, both results reported; then advisor + Arjun.
13. **Near copies** (report only, no bar, no exclusion, no selection). For every test program: the highest mean orbit IoU (res 128, the test
    program's rig) to a train program of its kind and budget. Bands [0, .80), [.80, .90), [.90, .95], (.95, 1]; count and mean STOP D
    IoU per band. The script is written and tested on train against val-A before the look; on test it runs only after the STOP D
    rows are written.
14. **Data order before the first run.** Last generator set merged and family coverage checked → codec bake-off (D54) and codec freeze → candidates →
    `--refs seen` contamination (senior) and the held one (Arjun, counts only) → `final`, manifest SHA committed → stores → point 3 → the
    table below filled and committed → run 1. Each freeze needs a FINAL ruling.

| To fill before run 1 | value |
|---|---|
| manifest, canaries, codec fields, step-7 store SHA | |
| N train programs, P positions, N val-A | |
| dtype, r, S | |
