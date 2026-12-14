# Advisor (xhigh) — D52 O2 scope review, 14 Dec 2026

Asked about: C ABI + ctypes vs pyo3/abi3; (A) keep the Rust raster; (B) port the op layer; (C) lstsq in Rust; (D) the order and
the STOP C path; (E) integrity risks. Verdict: **APPROVE WITH CHANGES** overall. These are the rulings as given (lightly
condensed); they bind O2.

**0. Do this first (30 min): the arithmetic.**
- The fixed leaf costs add up to 0.75 ms/child: head .30 + trunk/K .20 + canvas/K .16 + rgb .09.
- At 595/s, that leaves 0.93 ms/child for build + mask + render.
- Measure leaf-render ms/child with the Rust keys on watchtower. If render + 0.75 leaves less than about 0.3 ms for build +
  mask, then 595/s is out of reach and the op port (B) is wasted inside this box. In that case: stop O2, re-measure with
  O1 + raster, and the 328–595 band applies. The mask counts toward the leaf.

**ABI (C ABI + ctypes instead of pyo3/abi3): APPROVE WITH CHANGES.**
- Record this as a D15 amendment under 9(vii).
- Add an ABI/source-hash handshake (`pz_abi_version()` + a hash of src/*.rs). Refuse to load on a mismatch.
- Add to every R11 provenance row: the lib sha256, the rustc version and the arm.
- Python wrappers check dtype, shape and contiguity. Rust returns status codes, and no panic may be reachable from valid
  input.
- Run pytest with POLYZERO_NATIVE=0 and with POLYZERO_NATIVE=1.
- Packaging (a wheel and a Windows build) comes after the box; it stays open.

**A. Rust raster: APPROVE WITH CHANGES.**
- It is an elementwise path, so it needs byte identity. Check it on every STOP C harness child (well + watchtower, all
  rules) and on the 45, at the harness res/views/grid.
- Report leaf-render ms/child.
- `native` defaults to False everywhere outside the search harness.

**B. Op-layer port: APPROVE WITH CHANGES.**
- Make one call per sibling set, not one per op. The parent's CSR is cached; K child ops go in and K CSR meshes or error
  codes come out. Keep CSR in the search cache.
- Port `op_wmax` too, since the mask is in the leaf.
- Do NOT port the `_clamped` bisection. If native hits too_wide, fall back to Python for that child and count it; under the
  mask that count must be 0.
- Cache `analyse` of the parent prefix in pure Python.
- Write the control arm and the Rust in lockstep, one op at a time. Each op must be byte-identical between control and Rust.
- Pre-register the ≥ 2x unit: the masked-children leaf build including the mask, the worse of well/watchtower, CPU-4,
  run alone.

**C. lstsq: two-tier, but REJECT Jacobi on AᵀA** (it squares κ).
- Instead: Householder QR of A, then one-sided Jacobi SVD of R. Zero every σ ≤ 1e-6·σmax and take the min-norm solution.
  Use the same algorithm in the control arm.
- Log rank == numpy's rank on every call (0 mismatches allowed), and count the σ ratios that fall in [1e-7, 1e-5].
- REJECT both the Python callback and the ≤ 2-normal closed form.

**D. The STOP C path: APPROVE WITH CHANGES.** Native leaves are legitimate under 9(i), on these conditions:
1. A DECISIONS row is written before any timing. It records the box end, the R12 fallback (no extension), the ≥ 2x unit
   and the equivalence criteria.
2. Equivalence passes before the timing run. A fix made after a timing means equivalence is re-run.
3. The arm is picked in a separate clean timing run.
4. STOP C reports the Python masked path, unmasked (b) and uniform alongside.
5. The chosen arm becomes the search default, which triggers 9(v): the gate (d) reference rebuild, ablation (c) and wall
   attribution on the 45 (never H2).

**E. Integrity risks.**
- The global hook leaks: bind the path to the cache object. Make the judge, the dataset builders, NF/trace, ref_build,
  m1_gate and lifted_build raise if a non-Python path is active, and add tests.
- The build cache key has no path tag: tag it or use separate caches.
- The flip list must also cover:
  - extrude_max_residual / max_miter and the −0.999 wall check
  - the 180−1e-6 angle cut and the +1e-9 fan tie
  - the floor4(w_max) boundary and mask legality
  - the D21 sliver floor
  - arctan2 ULPs on AVX512 hosts
- Still missing from 9(iv): the same sibling ranking, and a pre-registered raster pixel tolerance for two-tier builds.
- Identify every set/dict iteration order that reaches an output or the first error. Rust never iterates a HashMap where
  the order matters.
- Kernel bugs found while porting are fixed in Python first, then the guard is re-run.
