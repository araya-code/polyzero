# Nano latency spike v1 (M2 step 3, 14 Dec 2026 ~06:20-06:35)

`scripts/nano_spike_v1.py --threads 4` (advisor 14 Dec: APPROVE WITH CHANGES, applied; native Linux, Ryzen 9 5950X, 4
threads, interop 1, GPU hidden, idle after the H1 gate). Random weights. Rows: `docs/m2/nano_spike_v1.jsonl` (run 1).
Examples: well (12 source parts, 620 tris) and watchtower (8 parts, 2754 tris; the largest by tris of examples/ + the
m1v2 reference programs). Network rows use 48 part tokens.

## Result: the network is no longer the bottleneck. The per-leaf render is.

**Best per configuration (e2e = one whole leaf, CPU-4):**

| design | nano5, views 4, grid 4 (16 canvas tokens) | v0 equivalent |
|---|---|---|
| full trunk per leaf, fp32 | **170** leaf/s (network alone 311) | 93 (views 6, grid 8, full render) |
| full trunk per leaf, int8 (fast path off) | 200 (network alone 429) | 110 |
| shared prefix + value-only leaf head, fp32, beam 8, K 32 | **296** valued children/s; 300 expansions/s | n/a |
| same, int8 | 302 / 300 | n/a |

nano10 is about 7% slower in the prefix design (274 at v4/g4) and about 30% slower with a full trunk per leaf (117).

**Per-leaf time (nano5, prefix, beam 8, K 32, well): 3.4 ms in total.**
- Non-network work: **2.66 ms**.
  - Incremental render: 1.93 ms.
  - Build: 0.61 ms. This is the cache-hit pose change; the single-part miss timing crashed in run 1, so it is re-measured below.
  - RGB/diff: 0.08 ms.
  - Part-encode stub: about 0.04 ms.
- Network: about 0.6 ms (head 0.44, canvas CNN 0.18).
- Trunk: 3.3 ms per expansion, shared by K children.

**This sets the ceiling at about 376/s even with a free network.**

## Render (rows 1-2)
- **Full raster vs incremental (6 views, 64 px):**
  - Well: full raster 5.6 ms, incremental (changed part + mirror twins) 2.15 ms on average, 3.7 ms at most.
  - Watchtower: full raster 7.2 ms, incremental 2.7 ms on average.
- **Exactness:** the composite matches the full raster on every check: 0 mismatched colour pixels in 20 composites (12 for the well, 8 for the watchtower) at each resolution and view count. Depth ties did not occur here, but a tie-safe composite is still needed (STOP C).
- **Fixed overhead:** a single small part costs about 2 ms. That is close to the per-call overhead of the torch rasteriser (bucketing, scatter, CPU tensor setup), not the triangles themselves.
- **Cache memory:** 6 views × 64² × 5 B is about 123 KB per node state (82 KB with 4 views).

## What this means for STOP C (advisor + Arjun; nothing applied)
1. **The design candidate is the shared prefix + value-only leaf head, views 4, canvas grid 4, nano5 or nano10.** The trunk runs once per expansion, with parents batched over the beam. Children are value-only until expanded. Rendering is incremental and append-only, with a full re-render otherwise, always in the target rig. int8 adds only about 2%, so it is not worth a separate runtime yet.
2. **The next speed item is the small-part render path, not the network.** Options:
   - render the K children of one expansion in one batched call;
   - a lean path for small triangle counts (numpy, or a vectorised single-bucket call);
   - lower resolution for leaves.

   About 0.5 ms per child would give about 600 valued children/s at this network cost. That needs a byte-identity A/B like `scripts/raster_ab.py`, or an equality check against a full raster.
3. **The 400 target must be re-derived (advisor), not lowered to fit.** As written, no Nano qualifies under any design measured. Per ARCHITECTURE principle 6 the Judge eval (0.05-0.33 s on CPU-4) is still 15-100× a leaf, so derive leaf/s from the Fast budget and leaves per build (step 8 design).

## Run 2 (14 Dec 08:25, `--render-only`, same machine and threads): build miss + batched children
- **Build after a single-part change (cache miss, one part's ops perturbed):** well 0.80 ms, watchtower 3.5 ms (a 16-segment
  cone/cylinder part with many tris), against 0.6 / 0.4 ms for a cache-hit pose change. Render rows repeat run 1 within 3 %.
- **Batched children (`rasterise_many`, spike only): the K children of one expansion in ONE rasterise call,
  byte-identical to K separate calls in all 12 checks (depth and triangle ids, `torch.equal`).**

| example | views | K 8 | K 16 | K 32 (ms per child; separate calls ~2.0-2.4) |
|---|---|---|---|---|
| well | 4 | 0.70 | **0.45** | 0.51 |
| well | 6 | 0.88 | 0.75 | 0.70 |
| watchtower | 4 | 0.90 | 0.80 | 1.57 |
| watchtower | 6 | 1.09 | 1.58 | 2.46 |

  It slows down at large K x tris because the spike tests every triangle against every (child, view) pair and masks
  the result, so the cost grows with K² x tris. The production version projects only each child's own triangles. That
  cost is linear in K, and the same check applies (byte equality against separate calls).
- **What this does to the leaf (nano5, prefix design, views 4, grid 4, K 16, well):** render 0.45 + build miss 0.8 + diff 0.08
  + part-encode stub 0.04 + network about 0.6 ms = **about 2.0 ms per valued child, about 500/s**. The 3.5 ms trunk is shared by the K children.
  With a linear batched raster the watchtower would be close to that too; its build miss (3.5 ms) is then the largest item.
  The build cache keyed per part (D30 digest) already holds the parent's parts, so only the new part is built.
- **So 400 leaf/s on CPU-4 is reachable with the prefix design + batched children.** The figure still has to be re-derived at
  STOP C (advisor), not assumed.

## Still open
- Part encoder: a stub; the real D30-digest part features are not measured.
- 96 vs 48 part tokens (plan step 3): run 3 is queued after the H2 baseline.
- ORT fp32/int8 (plan step 3) not measured: an optional `[runtime]` extra, and nothing is installed in the gate venv. int8
  agreement can only be judged on trained weights (rule: >= 98 % top-1, value MAE gap <= .01), so it is deferred to step 7.
