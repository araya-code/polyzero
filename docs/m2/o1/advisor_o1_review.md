# Advisor (xhigh) rulings on D52 O1 — 14 Dec 2026 ~20:55 IST

Verbatim report (read-only review; asked: NF rounding, mask rule A vs B, w_max closed forms).

**Rulings on D52 O1** (I read the evidence doc, my earlier review, D52/D53, `build.py` diff, `width_nf.py`, `width_fit.py`, `ops.py` inset/bevel, the codec in `actions.py`, and `wmax_summary.json`. I ran nothing that writes.)

**1. NF case (a) = round(use, 4): APPROVE WITH CHANGES.**
My "full float precision" could not work. The codec itself decodes `round(·,4)`, so I contradicted myself. You were right to reject changing the validator or the clamp: both are frozen kernel semantics and would break the M1.8 reference. This replaces the byte-identical test for case (a):
1. `normalise` checks `is_normal()` on every program it outputs. If one still needs a repair, it is excluded and counted, never stored. Monotone legality is not proven, and an earlier rewrite shifts the parent mesh of later ops.
2. Idempotence: normalising an NF program changes nothing (canonical bytes equal).
3. Compare the whole program, not just the op: face tuples, seams and frames for every part and every attached child.
4. Vertex shift max |dv| is reported per program. Above 1e-4 m it is an assert that stops the run, not just a report line. Bevel directions are `u/sine`, so they can amplify the 5e-5 rounding.
5. The judge and hard gates are re-run on the NF build. Report |dIoU| against the clamped build. A program whose gate verdict flips is counted and flagged.
6. `trace()` must assert that the build has no prefix cache. Ops replayed from the cache skip `_observer.at` and clamp reporting, so a cached build would lose events.
7. Before commit: the kernel fingerprint check plus a rebuild of the M1.8 45, byte-identical with the hook present.
8. Record this as a D52 amendment made before any result used it, so R1 is not triggered.

**2. Mask rule B: APPROVE WITH CHANGES.**
Rule A was over-conservative because the residual is continuous. B is an exact mask at the (bin, residual) level, and it is non-restrictive, so R3 lets it land now. Log rule A as rejected in APPROACHES (R14). Changes:
1. Use `cap = floor4(w_max)`. A bin is legal iff `cap >= 1e-4` and `bottom4(k) <= cap`, not `<= w_max`. Otherwise a decode capped below the bin falls outside it and re-encodes to a different bin. Fix `o1_wmax_check.py:126` to match.
2. Clip the residual at decode to the bin's range. The head is an unbounded `nn.Linear`, so without the clip "smallest decodable width" is undefined (bin 0 can round to 0.0). Define the edge bins' ranges and add a synthetic test for a real width outside [0.0005D, 0.5D].
3. When no bin is legal (w_max None, raise, empty selection, or cap below the bottom bin), mask the op kind or selection upstream. Never feed an all −inf softmax (NaN). Test it.
4. The extrude `inset` field follows the same rule, and inset = 0 is always legal.
5. One mask function, imported by the dataset builder, the training loss and the decoder. The dataset build asserts that each real bin is legal and that `decode(encode(real)) == real`. Store w_max and cap in every record.
6. The probe counts any KernelError, any `_clamped` entry and any empty no-op, not only too-wide. Planarity raises `bevel_complex_corner`, which surfaces as a build failure, not a repair. Also probe exactly at `cap`. As report-only, give post-op failures (weld, coincident faces, D21 sliver) near w_max: weld is 1 mm, so the top of the legal band will collapse edges.
7. The search dedupes children by decoded params, because every residual above the cap decodes to one width.

**3. w_max closed forms and cost: APPROVE WITH CHANGES.**
Checked against `ops.py`, these match the kernel: inset edge inversion; the Newell quadratic (newell is the sum of p_k × p_{k+1}, so a0/a1/a2 expand correctly); bevel `one` (half·sine); `many` (half·sine/dot(u,d), dot > 0 only); `corner` has no limit of its own; face inversion goes through the corner map; bent faces are the `many` faces with more than 3 corners. On the 0.90 ratio: from `treasure_chest.py:85`, `bev = 0.45·Hl` (limit ≈ 0.5·Hl) looks like unclamped generator widths, so not a monotonicity hole, but confirm whether the 371 rows are unclamped. Fixes:
1. `_edge_limits`: when `base <= 0`, append 0.0 whatever the sign of `s`. The kernel fails at every width, but today the code adds no limit when `s >= 0`.
2. `_quad_first_root`: use the stable form `q = -(a1 + copysign(r, a1))/2`, roots `q/a2` and `a0/q`. Replace the absolute `1e-300` test with a relative one (`|a2|·a0 <= 1e-12·a1²` → linear).
3. Planarity:
   - When `w = inf` and bent faces exist, the check is skipped today (`planar_unbounded`). Cap w at the top decodable width (top of bin 31) first, then check.
   - Checking only at `top` and then bisecting assumes planarity is monotone, which is unproven. Sample about 64 uniform points plus the bin edges, then bisect inside the first failing bracket.
   - Both cost nothing in the corpus (0 triggers), so make them conservative.
4. Cache key: (prefix key, faces or edges, selector). Inset and extrude-inset share the face prep. Bevel `segments` does not enter w_max, which is correct.
5. In the re-measure, report mask ms per child and the cache hit rate (as planned).

Files: `/home/arjun/polyzero-m2/polyzero/kernel/width_fit.py`, `/home/arjun/polyzero-m2/polyzero/kernel/width_nf.py`, `/home/arjun/polyzero-m2/polyzero/kernel/build.py`, `/home/arjun/polyzero-m2/scripts/o1_wmax_check.py`, `/home/arjun/polyzero-m2/polyzero/model/actions.py`, `/home/arjun/polyzero-m2/docs/DECISIONS.md` (D52 amendment), `/home/arjun/polyzero-m2/docs/APPROACHES.md` (rule A rejected).
