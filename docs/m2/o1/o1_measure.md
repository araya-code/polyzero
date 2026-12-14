# D52 O1 — measurements before the normal form and the mask land (14 Dec 2026, evening session)

Code (uncommitted at the time of writing, on wip/m2 after 169ac0a):
- `polyzero/kernel/build.py`: an **observe-only hook** (`_observer`, None in every normal build). `_local` reports
  each op, `_clamped` each D22 clamp (asked, used | None), `apply` each D22(a) empty-selection no-op. Nothing else
  changed; kernel fingerprint check pending.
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

**Provisional rule (applied, pending the advisor):** NF (a) stores `round(use, 4)`.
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

## 4. The mask rule — decision needed
Length bins: 32 log bins over [0.0005 D, 0.5 D], ±12 % per bin (residual ±step/2).
- **Rule A (review change 3 as written):** a bin is legal only if its largest decodable width (residual +step/2,
  rounded to 4 dp) ≤ w_max. **Masks the real token of 371 / 3,767 bevel ops** (all treasure_chest, real width =
  0.90 w_max; 6.9 % of the kind's bevels). A masked real token cannot be trained (masked log-softmax target = −∞)
  and restricts what can be built (R3).
- **Rule B (proposed):** a bin is legal iff its smallest decodable width ≤ w_max; the decoded width is then capped:
  `width = min(decoded, floor4(w_max))` (residual cap). **Masks 0 real tokens**; never decodes a width above w_max, so
  0 too-wide raises by construction (the probe test checks it). Training = decoding: real NF widths are 4-dp numbers
  ≤ w_max, so their residual targets are inside the cap.
