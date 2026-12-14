# Advisor review of the leaf design study / D52 / D53 (14 Dec 2026 ~21:10 IST, effort xhigh)

**Verdict: APPROVE WITH CHANGES.** The direction is right (no bar lowered, the leaf is fixed where the time is). O1 has
exactness holes and a mask-cost blind spot. R3 contradicted O1 as first written.

## Required changes (all accepted; recorded in D52/D53)
1. **O1 normal form (NF), defined per case:**
   - (a) inset/bevel clamped: width := `use`, at full float precision (generators use `r4`, the codec decodes
     `round(·,4)`; no store or canonicaliser step may round it);
   - (b) inset/bevel clamp returns None: drop the op;
   - (c) **extrude whose inset clamp returns None: inset := 0, keep the extrude** (dropping it deletes geometry,
     build.py:134-137);
   - (d) D22(a) empty-selection no-ops: drop.
   - Tests: NF is idempotent; every part builds byte-identical (verts, faces, frames); the judge is re-run with identical
     measures (not inherited); finalize is idempotent on the dropped-op paths; NF programs make zero `_clamped` calls.
2. **Measure first:** clamps and no-ops per kind on the 5,400 pilot programs + the 45 (the study checked only the 7).
   D_mean stays 41.6 (D50(3)). NF never moves the bar down. token_field_hist keeps its frozen sha.
3. **The mask is a conservative filter, not "exact":**
   - the bisection grid depends on the requested width;
   - legality is not proven monotone (the newell area check is quadratic in width; bevel planarity is non-linear);
   - a bin is legal only if its largest decodable width (residual included, after rounding) is ≤ w_max.
   - Test: for every (prefix, selection) in the pilot corpus + the harness, try every bin edge, the residual extremes
     and 32 uniform points in (0, w_max] → 0 too-wide raises.
   - The clamp stays as the backstop (refine, hand-written programs).
4. **The mask has a cost:**
   - Bisection per distinct selection ≈ one clamp (12–59 ms), and every width child pays it.
   - Require a checks-only / closed-form threshold from the prep records (linear for corner/one/many and edge
     inversion, quadratic for area), confirmed by one real run, with bisection as the counted fallback.
   - Report mask ms per child. If the mask makes builds slower, it becomes lazy and NF still lands.
   - The study must say plainly: O1 alone (~430/s) passes 20 % but not 10 %.
5. **O1 is an amendment to actions_v1** ("validator's rules" did not cover kernel feasibility): store w_max per width op
   in the dataset; train with a masked log-softmax so training = decoding.
6. **NF lands before dataset v0 is frozen** (step 6 depends on O1).
7. **STOP C re-measure pre-registered now:**
   - uses the decoder's real mask function; unmasked rule (b) and uniform are reported alongside;
   - p48 pass = M2 without Large; Large (96 parts) needs p96 to pass too;
   - deadline: before step 8 starts;
   - **outcome table:** ≥ 595 → the largest trunk that passes; **328–595 → the 20 % share applies, no further leaf
     round**; < 328 → nano5, FAIL recorded, gate (b) wall decides at step 8.
8. **Train nano5, nano10 and nano15.** The trunk is chosen by the STOP C rule only, never by STOP D or test scores.
9. **O2 (compiled hot path) conditions:**
   - (i) search only (leaves + the refine inner loop). The Python kernel and current raster rebuild and judge every
     final output, every dataset record and every judge call.
   - (ii) the numpy fallback is always installed and picked automatically; the full pytest suite also runs with the
     native path disabled.
   - (iii) abi3 wheels for the baseline ISA (no AVX2 requirement), no fast-math, no new runtime deps, licences recorded.
   - (iv) equivalence: byte identity on elementwise paths. Where the reference uses BLAS/LAPACK or pairwise sums: same
     outcome codes and face tuples on the 4,498 guard + every harness child; verts within a pre-registered tolerance
     (e.g. 1e-9·D); 0 flips at discontinuities (weld grid, EPS, planar_tol); raster within a pre-registered pixel count;
     same sibling ranking.
   - (v) if it becomes the search default: reference rebuild for gate (d) under D44(11) rules; ablation (c) on the same
     path; the wall gain attributed (Rust vs policy) on the 45, never on H2.
   - (vi) **control arm** inside the 2-day box: a pure-Python scalar rewrite of the same functions. Rust is kept only if
     it beats that by ≥ 2× (D29).
   - (vii) record as a D15/plan amendment. Kernel semantics freeze for M2: changes go to Python first, then the port,
     then the guard.
10. **Step 8 pre-registered now, before dataset v0:**
    - generator val split by seed: val-A for checkpoints, val-B for the O3/O4 comparison;
    - arms: A = token-level K16 beam 8 (default), B = part-level, C = sequential halving on A (root-level only; no MCTS
      in M2);
    - equal wall on CPU-4, ≥ 3 seeds, one paired run per arm, checkpoint fixed beforehand;
    - adopt B or C only if reach ≥ A and IoU ≥ A − .002 with ≥ 1.3× less wall, or IoU ≥ A + .005. Otherwise A;
    - neither can lower the STOP C bar (D47(2): only upward).
11. **D53 fixes:**
    - R1: a protocol change made after a result never turns that run into a pass. A new run is needed and both are
      reported.
    - R3 reworded: choices that *restrict* what can be built need a trained-model comparison; choices proven
      non-restrictive by exhaustive round-trip tests may land now.
    - R9 replaced: every failure mode that can corrupt data, the verifier, a gate or held-out isolation gets a test,
      whatever its estimated probability.
    - R5: canaries in both directions (known-bad must fail, known-good must pass), frozen with a sha, tagged, never
      trained on.
    - The style add-on *is* on-PC adapter training: one user-triggered adapter, with R6 regression + undo, never merged
      into the base without consent.
    - Concept Cards are generated from the generator blueprints (one source of truth); text-prompt use after v0.1.
12. **New rules:** R11 provenance (commit, PYTHONHASHSEED=0, seeds, kernel/judge/codec versions in every record and
    run); R12 every investigation gets a time box and a pre-registered fallback; R13 data = what is built (NF), repairs
    counted, never silent; R14 negative results go to APPROACHES.md.

## Answers
- **a.** Deferring 20 % is right: build + render are 76 % of the leaf and nano5 vs nano10 differ by only ~8 %. It would
  become goalpost-moving only if left open-ended; change 7 closes it.
- **b.** Masking at w_max is right (masking at 0.45·w_max would remove real tokens). The D21 sliver floor is a judge
  rule, not part of the mask: count it, report it, decide it separately. NF does not reduce expressiveness and removes
  many-to-one targets. Apply NF to exported programs too (report-only now).
- **c.** O2 is acceptable under D29 only with 9(i)–(iii). Byte identity across numpy/LAPACK vs Rust is not achievable,
  hence the two-tier rule 9(iv).
- **d.** The step-8 protocol had to be pre-registered now (change 10).
- **e.** Literature claims were not checked by the advisor; no decision depends on them.
