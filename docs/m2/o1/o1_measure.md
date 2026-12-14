# D52 O1 — measurements before the normal form and the mask land (14 Dec 2026, evening session)

Status (14 Dec ~21:45 IST): advisor rulings in `advisor_o1_review.md` (all three APPROVE WITH CHANGES, all applied);
recorded as the "D52 amendment (O1)" row in docs/DECISIONS.md. Code on wip/m2 after 169ac0a / 0d21d17:
- `polyzero/kernel/build.py`: an **observe-only hook** (`_observer`, None in every normal build). `_local` reports
  each op, `_clamped` each D22 clamp (asked, used | None), `apply` each D22(a) empty-selection no-op. Nothing else
  changed; kernel fingerprint 4498/4498 identical (twice: after the hook, after the cached-build guard + codec clip);
  the 45 + 7 build digests byte-identical vs 169ac0a.
- `polyzero/kernel/width_nf.py`: `trace`, `normalise` (cases a–d), `is_normal`.
- `polyzero/kernel/width_fit.py`: closed-form `w_max` from the prep records (`inset_wmax`, `bevel_wmax`, `op_wmax`).
- `scripts/o1_clamp_census.py`, `scripts/o1_wmax_check.py`. Evidence: `census.json`, `wmax_summary.json` here.

## 1. Clamps and no-ops per kind (advisor change 2)
Corpus: all 5,400 pilot rows regenerated (5,394 yielded + 6 not yielded), the 45 (targets/m1v2), the 7. Never H1/H2.

| group | programs | with a repair | events |
|---|---|---|---|
| pilot fence_section | 1200 | 0 | — |
| pilot pine_tree | 1200 | 0 | — |
| pilot rocket (yielded) | 1794 | 0 | — |
| pilot treasure_chest | 1200 | **534 (44.5 %)** | 534 bevel clamps (all `use`, none dropped) |
| pilot not yielded (rocket) | 6 | 0 | — |
| the 45 | 45 | 2 | 1 bevel clamp, 1 extrude-inset clamp |
| the 7 | 7 | 0 | — |

Cases (b) clamp → None, (c) extrude-inset → None and (d) empty selection: **0 in the whole corpus.** They get
synthetic tests (R9), not corpus evidence.

## 2. Finding: the IR rounds every number to 4 decimals before building
`ir.ops` rounds every parameter to `canonical_decimals: 4` inside `analyse`, which `build` calls first. The D22 clamp
builds `use = 0.45 × low` at full precision inside the kernel, but **a program cannot store a full-precision width**:
it is rounded to 0.1 mm when built. So review change 1(a) ("width := use at full float precision", "byte-identical
build") cannot hold without changing the validator or the clamp (both frozen kernel semantics, D44(11)/D52 9(vii)).

**Rule (advisor ruling 1, APPROVE WITH CHANGES):** NF (a) stores `round(use, 4)`, checked by the verify regime
(is_normal on every output, idempotence, whole-program faces/seams/frames, max |dv| <= 1e-4 m asserted, judge/gates
re-run with gate flips counted, `trace` refuses a cached build).
- It builds with **0 repairs** on every NF program (`use ≥` the 5 mm floor and `use = 0.45 × low`, so +5e-5 m stays
  far below `low`).
- NF is **idempotent** on all 536 rewritten programs; faces identical; vertex shift vs the clamped build
  **≤ 4.96e-5 m** (the rounding), reported per program.
- The NF program's own build is the record (R13: data = what is built). Cases (b)–(d) stay byte-identical (no rounding).

## 3. Closed-form w_max (advisor change 4) — validated on 11,831 width ops of the NF corpus
| | bevel | extrude-inset | inset |
|---|---|---|---|
| ops | 3767 | 5987 | 2077 |
| real op **builds at w_max** | 100 % | 100 % | 100 % |
| real op **fails at w_max·(1+1e-3)** (tight) | 100 % | 100 % | 100 % |
| real width ≤ w_max | 100 % | 100 % | 100 % |
| planar-face bisection fallback used | 0 | — | — |
| width-independent prep failure | 0 | 0 | 0 |
| w_max ms (selection + prep + closed form) | 0.57 | 0.48 | 0.46 |
| 13 real runs at the real width (≈ one clamp's run count) | 1.74 | 0.95 | 0.89 |
| real / w_max, p50 / p99 / max | .34 / .90 / .90 | .20 / .69 / .81 | .40 / .60 / .60 |

Most of the w_max time is the selection + prep the op computes anyway; the closed forms themselves are cheap.

Census of the NF regime (536 rewritten programs): 0 NFError, 0 gate flips, max |dIoU| 5.16e-4, max |dv| 4.96e-5 m.

## 4. The mask rule — decided: rule B (advisor ruling 2); rule A rejected (APPROACHES Q8)
Length bins: 32 log bins over [0.0005 D, 0.5 D], ±12 % per bin (residual ±step/2).
- **Rule A (review change 3 as written):** a bin is legal only if its largest decodable width (residual +step/2,
  rounded to 4 dp) ≤ w_max. **Masks the real token of 371 / 3,767 bevel ops** (all treasure_chest, real width =
  0.90 w_max; 6.9 % of the kind's bevels). A masked real token cannot be trained (masked log-softmax target = −∞)
  and restricts what can be built (R3).
- **Rule B (proposed):** a bin is legal iff its smallest decodable width ≤ w_max; the decoded width is then capped:
  `width = min(decoded, floor4(w_max))` (residual cap). **Masks 0 real tokens**; never decodes a width above w_max, so
  0 too-wide raises by construction (the probe test checks it). Training = decoding: real NF widths are 4-dp numbers
  ≤ w_max, so their residual targets are inside the cap.

Rule B as built (`polyzero/model/width_mask.py`): cap = floor4(w_max); bin k legal iff cap >= 1e-4 and bottom4(k) <= cap;
residual clipped to +-step/2 at decode (`Q.width_len`, also the extrude inset); decoded width = min(decoded, cap); no
legal bin -> the op kind / selection is masked upstream; extrude inset 0 always legal.

## 5. w_max re-check after the advisor's fixes (out/o1_v2, `wmax_summary.json`)
11,831 width ops, same table as section 3: builds at w_max / tight / real <= w_max all 100 %; rule A masks 371 real
bevel tokens, **rule B 0**; `check_real` (bin legal + decode(encode(real)) == real) **0 failures**; bent-face bisection 0
in the corpus; vectorised planarity = scalar path on all 3,767 bevel ops. w_max ms mean: bevel 0.74, extrude 0.64,
inset 0.62 (8 workers in parallel, not a timing run).

## 6. Exhaustive mask probe (`mask_probe.json`)
Contexts: every width op of the corpus (11,773 pilot + 38 of the 45 + 20 of the 7) and every width-op child of the
STOP C harness (rules empirical + uniform; 233 contexts). Widths per context: every bin edge <= cap, cap itself, 32
uniform points in (0, w_max]; bevel at segments 1 and 2. **1,128,877 probes, hard failures 0** (any KernelError, any
D22 clamp, any empty no-op). Bent-face bisection used on 12 harness contexts. Vectorised = scalar planarity on all
3,876 bevel contexts (counted as hard). Report-only post-op failures (finalize / coincident faces) by band: they are
the existing D21 / weld rules, not clamps (pilot: mid coincident 4,055, under 2 x weld coincident 3,800, top 10 %
concave 2,698 of 1.1 M probes).

## 7. The mask in the STOP C harness (`leaf_masked_smoke.json`; smoke, NOT a timing run)
`scripts/leaf_sibling_build.py --mask`. A bug found and fixed on the way: the Masker's parent-mesh replay called the
re-exported `build` function's `.apply` and a bare `except` hid it, so every part past its first op went unmasked
(true clamps stayed 11 -> 2 well, 23 -> 19 watchtower). Now it replays through the kernel's own `_local` and only
catches KernelError / IRError (parent build failures counted: 0). The harness also now counts **true** D22 repairs via
the observer (the old `clamped_children` counted every `_clamped` call, i.e. every width op built).

| | rule (b) unmasked | rule (b) masked |
|---|---|---|
| well children / true-clamp children | 706 / 11 | 540 / **0** |
| watchtower children / true-clamp children | 616 / 23 (22.6 ms each) | 505 / **0** |
| empty no-op children (watchtower) | 2 | 0 |
| not identical (cached vs uncached) | 0 | 0 |
| mask ms per child (well / watchtower) | — | 0.06 / 1.02 (scalar planarity) -> see below |

Watchtower mask cost was dominated by the bent-face planarity check (320 faces x ~96 widths, scalar Newell: 400 ms on
one context). Vectorised over widths x faces (same decisions bit for bit): op_wmax total 771 -> 271 ms on the
watchtower contexts; the rest is selection + bevel prep (`normal` / `newell` / `_cross`), the same hot path O2 targets.
The pre-registered STOP C re-measure (run alone) gives the real numbers.
