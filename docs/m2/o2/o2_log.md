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

## 4. Run 2 declaration (advisor 15 Dec, Q2), written BEFORE any cut (15 Dec ~02:35 IST)
Run 1 evidence frozen in docs/m2/o2/run1/ (keep.sh, log, 6 JSONs, SHA256SUMS). Run 1 stays "not kept" forever.

**Diagnostic (logged, not a keep timing; 15 Dec 02:19, 492da5c, load .2-.7, timing wrappers add a little):** Rust arm,
ms per child, well / watchtower: unit .274 / .317; analyse .078 / .066; Mesh.moved .070 / .084; `_local` (kernel incl.
numpy prims) .086 / .142; `_cached` overhead ~.03 / ~.04. Well binds: the shared time must fall by >= .113 ms/child.

**Closed list of cuts** (exact, R2; only on the BuildCache-gated search path; the uncached / reference `build()` path
untouched; every memo bounded; they rely only on value sharing between siblings, which the harness's fresh decoded
Programs and the real M2 search both have):
- K1 `build()` cached branch: reuse the moved mesh of an unchanged part (memo on the BuildCache keyed by the part's
  cache key + `place.tobytes()`; the shared verts array is made read-only).
- K2 `analyse(..., memo)` memo path only (polyzero/ir/validator.py): a cheaper exact per-part key and memoised
  per-part field checks (same errors, same normal form).
- K3 `build()` cached branch: depth order / mirror axes / chain computed once per program structure (memo), and
  the PartMesh assembly.
- K4 `_cached` / `_part_key` / `_frozen_of` / BuildCache (polyzero/kernel/build.py): the part-key memo hit path and
  the cost of hashing the cache key.
Nothing else changes. mesh.py and build.apply / _apply / _clamped are not touched (the control arm's mirror hash).

**Frozen (sha256; any diff voids run 2):**
```
45474753236ab3569221a38adfcbc6b3f28f54b43f7960714a8c4a5e1026c45e  native/src/*.rs (name NUL bytes NUL, sorted)
902b0b8485412af6ccbccace13b9a9694804d1b3231784a7ff9cf38463dfb0c7  native/target/release/libpz_native.so
1fe7c9caf7a174c7de8c05c5145b77354260e8a01048037b34b04754fe2c6c4b  polyzero/native.py
87a42a8e0d1e7776da059fc2a8f5459404ff1b817b4915596e4ae7b1dc254d71  polyzero/kernel/scalar_arm.py
a6c6b19356c09be48fa6a35bbd6fe366bccc400903add205db6337bf8f05fa22  scripts/leaf_sibling_build.py
877abf91a029ffb11d262771eb87aaf2f1fee2825b59440ac1d90f231aa0d8e8  out/o2/keep.sh (= docs/m2/o2/run1/keep.sh)
cf9311900ddebef2f410cb2c6bb680a641d5fa780ff54b83f7d68d8abd57dc7a  polyzero/configs/default.yaml
41a0d0511c878c5ea84e93f35f7cd1055d41612fe16e7ab69a23d9b7c3e20f5c  polyzero/kernel/mesh.py
cf76e6469303c048f7c4cd508d73ca1e4658a8c268256e0402665b781e15df55  polyzero/kernel/ops.py
b4e790b8c3085d3ad03d9fde1100a903d7ccfdf21856b391bf0d7b6b85c3dd02  polyzero/kernel/selectors.py
aa84eb93ca0e3a77df83b80ea82bc64185157a91ce4a86063597891a2dc4f3f5  polyzero/kernel/width_fit.py
124832918082c6da0f02425f2e69950b5e4a7a51911d1493b2abe9d4030a6076  polyzero/kernel/prims.py
c1beb90caeab3844653ece5491667e4fda24954ebf5a03b4d4193d340d8dfb89  build._native_step (ast source segment)
68f08e50dbd36d145c955ba02b419e6941bcc283144e1b1705ab89b753cd1a35  build._local (ast source segment)
87758cb4c2a9735567e1fe4e7893ada63f9bca393e53a4120e24bb57738f3d60  build.apply + _apply + _clamped (ast segments)
```
**Before run 2:** fingerprint 4498 `--check` off / rust / scalar; harness 3 rules x 2 arms 0 differences; pytest
POLYZERO_NATIVE=0 and =1. **Run 2:** the same out/o2/keep.sh, 3 interleaved reps, alone, through
scripts/ops/run2.sh (checks the frozen list first, saves to docs/m2/o2/run2/). **Valid only if** per model, with
D = run-1 median - run-2 median for numpy (new_ms_per_child + mask_ms_per_child), control and Rust: D(Rust) >= 0 and
|D(control) - D(Rust)| <= max(.03 ms, 3 % of run-1 control) and the same for numpy. **Kept only if** control / Rust
>= 2.0 on both models. Exactly one run 2; its verdict is final for the box. Deadlines: cuts committed by 16 Dec 15:00
IST, run 2 launched by 19:00; else no run 2. Every diagnostic timing while developing is logged below.

Diagnostic D1 (15 Dec 02:24, 472abb8 + uncommitted K1 + K2 (marshal key) + K3, load ~.7-1.8 as it ran, not a keep
timing): unit ms/child well rust .206 / control .358 / numpy .494 (ratio 1.74); watchtower .263 / 1.182 / 1.718 (4.49).
Run 1 for scale: well .266 / .419 / .552. Arm-neutral so far (each arm -.06 on well). 0 not_identical on both arms.

### 4a. Cuts as built (all inside K1-K4; committed 15 Dec ~02:50)
- K1 `build._build_cached` (the cached branch; uncached `build()` unchanged): an unchanged part (same cached pre-pose
  mesh, rigid and pose objects, same parent-frame bytes) reuses its placed mesh, place, frame, mirror copies and
  PartMesh objects; shared arrays read-only; memo bounded by build_cache_limit.
- K2 `analyse(memo)`: memo keyed by `marshal.dumps(x, 2)` (version 2: no refs, no interning flag -> stable bytes;
  exact types; subclasses refused; plain values only stored); fast path for a program whose header and part structure
  passed before and whose every part's ops are clean (each distinct ops value normalised once); else the full
  analyse. Memo bound to one cfg object.
- K3 `_layout`: part order + mirror axes/copies per (name, parent, mirror) structure.
- K4 `_part_key`: marshal v2 key (plain values only; else the tuple key).
Diagnostics D2 (02:28, load 1.9, noisy) and D3 (02:33, load .4-.7, 2 alternating reps): well rust .190/.185,
control .336/.344, numpy .465/.459 (ratio 1.77/1.86); watchtower rust .247/.241, control 1.160/1.167, numpy
1.730/1.703 (4.69/4.84). Expected run-2 ratio on well ~1.8-1.9 (the remaining shared time is in frozen code: _local's
prefix keys, numpy prims, ir normalise, the harness outcome tuple).
Equivalence of the cuts vs the pre-cut cached branch (scripts/o2_cuts_check.py; build() takes the old branch for a
cache without `layout`): every harness child (3 rules x 2 models) + the 66 reference programs + the 7, one long-lived
cache per arm: 3,811 programs (3,664 built, 147 errors) **0 differences** and analyse(memo) = analyse(), for off,
scalar and rust (docs/m2/o2/run2/cuts_check_*.json). tests/test_build_cuts.py (31: 26 invalid one-field variants after
a primed memo incl. numpy/bool/bytes/np.str_ values, normal form, cfg binding, old-vs-new cached build both arms,
read-only sharing) pass.
**Before-run-2 equivalence (code d14dfef / 0ae9510, 15 Dec 02:38-03:13), all PASS** (docs/m2/o2/run2/eq/):
kernel_fingerprint --check 4498: off / rust / scalar differ 0 (rust + scalar: too-wide fallback 402, same counts as
run 1); harness uniform / empirical / empirical + mask x rust / scalar: not_identical 0, arm_not_identical 0, w_max
not identical 0 (both models); pytest POLYZERO_NATIVE=1: 1021 passed, 15 skipped, 1 xfailed; POLYZERO_NATIVE=0: 998
passed, 38 skipped, 1 xfailed (GPU hidden, timeout, watchdog).

## 5. Keep run 2 — 15 Dec 03:14-03:16 IST, cuts d14dfef, driver commit 58e1acd, alone (load .79-.86)
scripts/ops/run2.sh: frozen list 15/15 equal; the unchanged out/o2/keep.sh (keep.log "dirty 1" = the driver's own
run2_meta.txt, written just before; no code change). Every rep not_identical 0, arm 0, w_max 0. Medians (ms/child):

| model | Rust | control | numpy | ratio | D Rust / control / numpy (run 1 - run 2) | tolerance |
|---|---|---|---|---|---|---|
| well | .185 | .339 | .453 | **1.83** | .081 / .080 / .099 | .030 |
| watchtower | .243 | 1.139 | 1.702 | **4.69** | .062 / .085 / .052 | .037 |

**Verdict (pre-registered, scripts/o2_run2_verdict.py): VALID, Rust op layer NOT KEPT** (well 1.83 < 2.0). Final for
this box. STOP C arm: scalar (control-arm row). APPROACHES Q9.
