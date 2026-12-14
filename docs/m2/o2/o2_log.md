# D52 O2 log

## 0. Arithmetic check (advisor step 0), 14 Dec 21:29, alone (load < 1), commit 6aa6120
`out/o2/arith.sh`. Masked leaf build `--rule empirical --mask` (OMP 1); leaf render v2, K 16, 4 views, res 64, CPU-4,
torch vs `--native-raster rust` (both byte-identical to the torch v1 leaf on every row: "equal to v1 True").

| ms/child | well | watchtower |
|---|---|---|
| fixed: head .30 + trunk/K .20 + canvas/K .16 + rgb .09 (D50) | 0.75 | 0.75 |
| leaf render, torch | 0.48 | 0.85 |
| leaf render, Rust keys | **0.17** | **0.29** |
| masked leaf build (new cache) | 0.604 | 1.475 |
| mask (vectorised planarity) | 0.044 | 0.372 |
| total Python | 1.88 (532/s) | 3.45 (290/s) |
| total with Rust raster | 1.57 (637/s) | 2.89 (346/s) |

At 595/s (1.68 ms), watchtower can spend 1.68 - 0.75 - 0.29 = **0.64 ms** on build + mask. It spends 1.85 ms now, so it
needs about 2.9x. That is above the advisor's 0.3 ms cut-off, so the op port (B) goes ahead.
The watchtower build is dominated by the pose class: 128 children x 3.68 ms = 63 % of build ms.

## 1. Op port + control arm + equivalence (14 Dec, before any keep/reject timing)
- Native op layer (native/src/kernel.rs, finalize.rs, wmax.rs; abi.rs C ABI with mesh handles): loopcut, inset,
  bevel, taper, extrude (incl. extrude-inset), finalize + coincident, selectors, and op_wmax (inset / bevel w_max with
  the vectorised planarity scan). Prims, xform, mirror, array stay Python (xform reuses the parent handle's topology).
- **Extrude is byte tier, not two tier.** Its lstsq calls numpy's own LAPACK (`scipy_dgelsd_64_` in numpy.libs, address
  handed over by Python), with numpy's protocol (lwork query, Fortran order, lda/ldb, rcond 1e-6). 60,000 random
  cases: x and rank byte-identical. So every native op is held to bytes. This is stricter than pre-registered (3)(b);
  it was fixed before any timing.
- Control arm polyzero/kernel/scalar_arm.Arm: the same algorithm in pure Python scalars, op by op in lockstep (same
  float ops in the same order; the same dgelsd for lstsq), same apply/finalize/wmax contract.
- Guards (BLAS guard band + fallback as pre-registered): kernel_fingerprint --check (4498):
  - Rust: differ 0, fallbacks only "too wide" (402, D22 bisection stays Python).
  - Control: differ 0, same counts.
- Harness empirical + mask: arm_not_identical 0 and w_max not identical 0, for both arms (well, watchtower).
- Shared-overhead cut (helps every arm and the Python path; same keys, same meshes): analyse memo per part (exact repr
  key over plain values only) + ops list shared across siblings + _part_key memo per part.ops object, on BuildCache
  (search only).

Diagnostic smoke (NOT the keep/reject run; not alone: guards ran beside it), ms/child, build + mask:

| | well Rust | well control | watchtower Rust | watchtower control |
|---|---|---|---|---|
| before the memo | 0.376 | 0.515 | 0.358 | 1.290 |
| after the memo | 0.266 | 0.419 | 0.303 | 1.244 |

Watchtower ~4x, well ~1.6x: the well leaf is mostly Python orchestration shared by both arms (per part: cache key,
pose, `moved`, PartMesh; ~5.6 parts per child), so the kernel share is small. The pre-registered rule (>= 2.0 on both
models) is decided only by the clean run below.

## 2. Keep/reject timing protocol (fixed before it runs)
out/o2/keep.sh at a clean commit, alone (load < 1 before every step; no pytest or other PolyZero job), CPU only,
OMP 1, PYTHONHASHSEED 0. `leaf_sibling_build.py --rule empirical --mask --native {rust,scalar}`, 3 reps per arm,
interleaved (rust, scalar) x 3. Unit per model = arm_ms_per_child + arm_mask_ms_per_child (the arm's masked leaf build,
new prefix cache, + its op_wmax). Per arm per model: the median of the 3 reps. Ratio = control / Rust. Rust is kept
only if the ratio >= 2.0 on well AND watchtower (D52 amendment O2 (2)); every rep must also have arm_not_identical 0
and arm_wmax_not_identical 0, else the run is void.

## 3. Keep/reject timing run — 15 Dec 02:00 IST, commit 9000a42 (clean), alone (load 0.77-0.85 before each step)
out/o2/keep.sh, out/o2/keep.log, keep_{rust,scalar}_{1,2,3}.json. Every rep: not_identical 0, arm_not_identical 0,
arm_wmax_not_identical 0 (valid). Unit = arm masked leaf build + arm op_wmax, ms/child, median of 3:

| model | Rust (reps) | control (reps) | ratio control / Rust | Python numpy path (same runs) |
|---|---|---|---|---|
| well | **0.266** (.261 .266 .269) | **0.419** (.409 .419 .421) | **1.58** | 0.552 |
| watchtower | **0.305** (.303 .306 .305) | **1.224** (1.202 1.224 1.227) | **4.01** | 1.754 |

**Pre-registered verdict (D52 amendment O2 (2)): Rust op layer NOT kept** (well 1.58 < 2.0; the rule needs >= 2.0 on
both models). Raster keys stay kept (separate clause). Decision on what follows: advisor (xhigh), below.
Advisor (xhigh, 15 Dec ~02:05): verdict CONFIRMED. Run 1 = "not kept" forever. The rule is ">= 2.0 on both", as written
in section 2 before the run; the row's "worse of" wording is loose. Rulings: raster byte check on every harness child +
the 45 before STOP C (else torch raster); one run 2 allowed after declared shared cuts (section 4, frozen files, arm
neutrality, deadline 16 Dec 15:00 cuts / 19:00 launch); the control arm may become the STOP C search kernel through its
own DECISIONS row + guards. Contingency: if the chosen arm fails 9(v), the band is read from the numpy + Rust-raster
derived row of the same STOP C run.

### 3a. Raster-keys condition (advisor Q1) — PASS (15 Dec ~02:15)
scripts/raster_check.py: rasterise_many native (Rust key buffer) vs torch, torch.equal on depth + ids, sibling batches
of 16 as the leaf stacks them, res 64, views 4 and 6. Every harness child (well + watchtower; uniform, empirical,
empirical + mask), each child's per-part soups and whole soup, plus the 45 (52 s0 programs of docs/m1_8/ref_cpu16/progs,
per part + whole): 43,742 soups in 3,020 batches, **0 mismatches** (docs/m2/o2/raster_check.json, with provenance).
tests/test_raster_native.py (25 tests: the raster_identity edge cases, padded batches, tiny torch chunks, every example
per part at 64x4 / 64x6 / 101x4, the scalar control arm on small soups): pass. The Rust raster stays kept.

### 3b. STOP C driver + verdict (advisor Q4), committed before the run
scripts/ops/stopc2.sh ARM CODE_COMMIT [OUT]: ARM in {rust, scalar, python}; refuses a dirty tree, HEAD != CODE_COMMIT +
docs only, CODE_COMMIT not named in DECISIONS, Rust lib sha256 / src hash != keep run 1's provenance, scalar_arm sha256
!= the control-arm row's (87a42a8e…), an existing log. quiet() past 30 min, or a failed leaf build / spike -> VOID
(never read; relaunch once). scripts/stopc2_verdict.py reads the pre-registered selection mechanically (prefix_head,
fp32_shared, v4 g4 beam 8 K16, worse of well/watchtower, p48 + p96, nano5/10/15) and maps it to the band table; rows
chosen / python / derived numpy + Rust raster (e2e' = 1/(1/e2e - build_s_chosen + build_s_numpy)). Dry run on the D50
evidence reproduces report.md (316.5 / 295.5).
