# Design study: the search leaf, from first principles (14 Dec 2026, after the D50 re-measure)

Arjun (14 Dec ~20:30 IST) delegated the STOP C choice to Claude and asked for a deep rethink, not a patch:
"it is the base of our model … take multiple views … how humans model, how AI should do it … no chance of error."
This study is the evidence for D52. Nothing here changes code or a bar.

## 1. Why the leaf is the foundation
PolyZero's bet is **a small model + search + an exact verifier**, on a CPU. The rest of the field went the other way in
2026:
- **Feedforward program generation:** Code-Any-Shape (arXiv 2612.11712, 7 Dec 2026) is a 4B VLM that writes Blender
  programs from one image in one pass. It reports 80.7 % within CD 0.02 vs 47.5 % for the best proprietary model, about
  3 s on a GPU.
- **Direct artist-mesh generators:** autoregressive (MeshRipple, MeshWeaver, CVPR 2026) and flow matching (PolyFlow,
  Tencent, 2606.30673). All need a GPU. None gives part structure, guaranteed gates or editability.
- **Product low-poly modes:** Meshy (Topology Mesh, 2026) and Tripo P2.0 (quads, Sept 2026). They remesh dense outputs.
- **Render-and-compare agents** (VIGA): accurate, but about 200× the cost of feedforward.

A 5–15M model cannot out-know a 4B one in one pass. It can out-check it: search with exact build, render and judge
lets a small model correct itself, as AlphaZero/AlphaDev/AlphaGeometry do. **That only works if an exact check is
cheap.** So leaf cost decides whether the whole design works on a low-end PC.

## 2. Four views

### 2a. How a human low-poly modeller works
- Reference images and ortho views come first.
- **Blockout:** primitives per part, judged by silhouette and proportion from a few fixed views. The check is cheap, by
  eye, constant.
- **Decisions are per part** ("add a roof here"). **Numbers are tuned continuously** (drag until it looks right).
- Tools keep actions legal by construction (Blender's bevel has *Clamp Overlap*; inset stops at the face). A modeller
  never "tries" an illegal width.
- Details come last: bevel, inset, extrude. Then cleanup.

Lesson: branch on structure (parts), tune numbers by local optimisation, keep actions legal by construction, and check
often but cheaply.

### 2b. How AI systems do it (advantages / costs)
| approach | strength | weakness for our niche |
|---|---|---|
| direct mesh AR / flow (MeshRipple, PolyFlow, Meshy/Tripo) | broad shapes, one pass | GPU, large; topology faults; no parts or editability; low-poly by remeshing |
| feedforward programs (Code-Any-Shape 4B, CAD-Recode) | editable, execution-verified data | GPU-size; one pass cannot recover from its own error |
| render-and-compare agents (VIGA) | accurate | about 200× cost; big LLM in the loop |
| **guide + search + exact verifier (ours)** | small model punches above its size; every output passes hard gates | needs cheap exact leaves (this study) |
Our edge, to protect: CPU-only, part-structured clean programs, flat colour, hard gates always pass, and self-improvement
from the verifier.

### 2c. Our measurements (watchtower = the worse model, CPU-4, nano5, D50 re-measure)
- **Leaf, 3.16 ms per valued child:** build 1.49 · render .90 · head .30 · trunk/K .20 · canvas/K .16 · rgb .09.
- **Build 1.49 ms includes 0.94 ms of D22 width-clamp bisections** (51/616 children). The non-clamped mean is 0.60 ms.
  Clamped children are mostly *alternative ops* (another kind, other faces or inset) whose width does not fit the faces
  they selected (`clamp_diag`: 11 extrude-kind swaps at 11.9 ms, 4 bevel at 59 ms, 4 inset at 24 ms). The real example
  programs have **0** too-wide ops.
- **The kernel time is interpreter overhead, not maths.** cProfile of 20 full watchtower builds: 36k `_cross`, 35k
  `newell`, 64k `norm`, 10k `lstsq` calls, all on 3-vectors and small faces. The meshes are tiny (hundreds of vertices),
  so each numpy call costs µs of overhead for ns of maths. The same holds for the torch rasteriser at 64 px. Compiled
  code removes exactly this overhead.
- **Complete-part builds (cold, prefix cached):** well mean 1.34 ms, watchtower 7.95 ms (tower 28 ms, roof 20 ms:
  loopcuts + extrude). Pilot corpus (every 3rd yielded + the 7): P_mean **7.2 parts**, D_mean 41.5 tokens (5.8 tokens
  per part).

### 2d. The search view
- D47's bar assumes brute force: **B·K·D** exact children (K 16 at every token).
- **Granularity:**
  - Token-level search builds about Σ(op costs) per part per sibling. Part-level search builds the same total geometry
    (a part = its ops) but needs about 5.8× fewer renders and network calls.
  - Per B·K: token 41.5 × 3.16 = 131 ms; part about 7.2 × (7.95 + 1.36 + ~1.2 decode) = 76 ms.
  - **About 1.7×, not an order of magnitude.** Its quality effect is unknown without a policy.
- **Breadth:** Gumbel AlphaZero/MuZero (sequential halving, completed-Q targets) is built for small simulation budgets.
  It spends evaluations where the policy is uncertain instead of K at every decision. The gain is unknown until a
  policy exists.
- **Latent dynamics (MuZero):** would remove geometry from leaves, but trades away the exact verifier, which is our
  edge. Rejected as the primary path. Possibly a pre-filter later, with exact evaluation of the survivors.

## 3. Options
| # | option | leaf gain (watchtower) | effect on quality | measurable | risk |
|---|---|---|---|---|---|
| O1 | **width-fit legality mask** in decoding + **data normal form** (a too-wide width is stored as the width the D22 clamp builds, which is exact because the builder runs `run(use)`) | build 1.49 → ~0.6 ms, leaf ~3.16 → ~2.3 ms (~430/s) | **better**: the policy never learns or proposes illegal widths. The plan already requires "invalid actions masked using the validator's rules" | now (sibling harness + spike) | the w_max computation must be exact and cheap; it must be cached per (part prefix, selection) |
| O2 | **compiled hot path** (Rust via pyo3/maturin) for kernel ops, finalize and raster; the Python kernel stays the reference oracle | 10×-class expected on build + raster, leaf ~2.3 → ~0.9 ms; the network becomes the bottleneck, which is the healthy state (trunk size then buys quality) | none if equivalent | prototype on the 3 hottest paths first, then decide | cross-language float identity: numpy pairwise sums and LAPACK lstsq vs Rust. Needs a tolerance + gate-identity rule and a reference rebuild (as D44). Rust toolchain at build time (D29) |
| O3 | part-level vs token-level branching | ~1.7× | unknown | step 8, trained policy | must not be chosen by speed alone |
| O4 | Gumbel / sequential halving, adaptive breadth | ~2–4× (literature) | usually better at small budgets | step 8 | value calibration must hold (Seed-AI adoption: measure calibration) |
| O5 | share 20 % (D50 rule 5) | bar 595 → 328 | moves time from refine to search | now | does **not** pass today either (316.5 < 328) |

## 4. Recommendation (proposed as D52)
1. **STOP C stays FAIL at 10 % as recorded. No bar is lowered and the share is not changed now.** O5 alone does not
   pass and would hide the real cause.
2. **O1 now**, pre-registered before any run:
   - exact w_max per (mesh, selection), computed by the same bisection the builder uses, cached;
   - the decoder mask (bins > w_max are illegal);
   - the dataset normal form (clamped widths rewritten to the built width; build byte-identical);
   - tests: mask never removes the real token of any yielded program after normal form; masked children never clamp;
     normal-form programs build byte-identical.
3. **O2, prototype first (time box 2 working days):** compiled `_cross`/`newell`/face loops for extrude + loopcut + inset
   + bevel, and the scanline raster.
   - Measure the gain on watchtower/well against the Python reference with the 4,498-outcome kernel guard as the
     equivalence harness.
   - A full port only if the prototype shows ≥ 5× on its paths. This brings Arjun's "Rust after completion" forward
     for the leaf hot path only, because the search bet depends on it.
4. **O3 and O4 are pre-registered comparisons at step 8**, with the trained policy, at equal wall clock, on generator
   val + the 7 (never H1/H2). Quality decides; speed only breaks ties.
5. **STOP C re-measure after O1 (+ O2 if adopted)**, same frozen protocol. Pass at 10 % → Nano = the largest trunk that
   passes. Still failing → the 20 % decision then, with the real numbers.
6. **Not blocked meanwhile:** step 6 (all kinds + dataset v0) and step 7 training. Train **nano5 and nano10** both on
   the home GPU, and pick the trunk at the re-measured STOP C. Training does not need search speed.
