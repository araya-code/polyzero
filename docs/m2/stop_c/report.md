# STOP C (D47) — applied 14 Dec ~19:00: FAIL at the pre-registered 10 % share

**D_mean** (scripts/stop_c_dmean.py, dmean.txt): decisions = codec tokens (check: the 45 + 7 give 21.2, D47's example 21).
Pilot generators' 5400 yielded programs + the 7, mix tiny 20 / small 20 / medium 8: tiny 27.4, small 37.2, medium 87.8
-> **D_mean 41.6** (de-duplicated by token sha256: 41.6; only 14 duplicates). Medium = rocket (87.9) + watchtower (41).
**Bar** = 8 · 16 · 41.6 ÷ (share · 89.4 s): **595 valued leaves/s at 10 %**; 1191/s at 5 %; 298/s at 20 %.

**Spike run 4** (CPU-4, fp32, leaf batched, K 16, views 4 grid 4, beam 8; e2e valued leaves/s, the worse of well/watchtower):
| parts tokens | nano5 | nano10 | nano15 |
|---|---|---|---|
| 48 (load 1.70, alone) | 295.1 | 265.5 | 243.5 |
| 96 (re-run alone, load 0.85; first pass discarded: overlapped another job) | 302.6 | 260.9 | 231.7 |
int8 adds 1-3 %. Well alone: nano5 390-420/s. The watchtower (more parts) is the worse case everywhere.

**Result:** no trunk meets 595/s (best nano5 = 50 %). At share 20 % the bar is 298/s: nano5 sits on it (295 / 303).
Why the bar moved: D47's example used D_mean 21 (the 45 + 7, mostly tiny); the pilot generators' programs are about
twice as long (richer parts, medium rockets 88 decisions).

Per-kind notes (D49 condition 3): fence small_colour .33, rocket axisym .25 (pooled bars met).
Builder wall per eval (D47 (7), report only): not re-measured here.

## Rule 1 profile (D50), watchtower nano5 fp32 v4 g4 K16 beam 8, parts 96 clean pass: 3.306 ms per valued child
build miss 1.359 (41 %) · batched leaf render 0.806 (24 %) · leaf head 0.525 (16 %) · trunk/K 0.334 (10 %) · canvas/K 0.168 (5 %) · rgb diff 0.078 (2 %) · part encode 0.036 (1 %). Bar 595/s = 1.681 ms -> need -1.625 ms (build -> 0 alone: ~513/s).
Build miss inside (cProfile, 1000 misses, last part's prim size changed): finalize ~36 % (2.4 calls/miss; flat_convex_mask 22 %), whole-program validation (analyse + normalise) ~21 %, rotation matrices via np.eye ~14 %, cache-key hashing (_frozen) ~8 %; Program round trip 0.1 ms. Well ~ same (1.10 ms).
Advisor (~19:20): order build -> render -> head; each with the old path kept + an equivalence test (mesh sha / pixel-identical canvas / logits 1e-5 + same argmax + same programs); hit rates only from step 8's real sibling pattern (K 16 children of one parent, one part changed); cap caches, report peak RAM (D29); re-measure both models; 1-day box, one alone run.

## D50 re-measure (rule 2): one run alone, 14 Dec 19:47-19:51 IST, at 5be352d (load 0.16-0.78 before each step)
Evidence `docs/m2/stop_c/d50_remeasure/` (driver, log, leaf-build JSONs, spike rows, SHA256SUMS).
Leaf = op-prefix build cache (miss = step-8 sibling pattern, amendments 1 + 2) + leaf render v2 + shared-memory head; all exact
(kernel guard 0/4498 differ; render v2 = v1 byte for byte, composites 0 mismatches; head logits within 1e-5, same order).

**e2e valued leaves/s, CPU-4, fp32 (shared head), v4 g4 beam 8 K 16:**
| parts tokens | model | nano5 | nano10 | nano15 |
|---|---|---|---|---|
| 48 | well | 566.8 | 490.6 | 434.3 |
| 48 | **watchtower (worse)** | **316.5** | 290.9 | 271.0 |
| 96 | well | 520.1 | 433.4 | 374.0 |
| 96 | **watchtower (worse)** | **295.5** | 263.4 | 242.8 |

**Build miss, ms per child (1 thread), rule (b) = pass rule / uniform = reported:**
| model | (b) old cache -> new | clamped children (b) | clamp ms | clamp share of build | uniform new | uniform clamped |
|---|---|---|---|---|---|---|
| well | 0.729 -> 0.538 | 38/706 (5.4 %) | 1.80 | 18 % | 0.701 | 66/732 (9.0 %) at 3.16 ms |
| watchtower | 2.817 -> 1.491 | 51/616 (8.3 %) | 11.32 | **63 %** | 2.847 | 82/639 (12.8 %) at 17.35 ms |
Per position class, watchtower (b) new ms: end .39 · new_part .39 · next_op .90 · pose 4.75 (old 10.08). Old first-op miss (reported
alongside): watchtower 1.195 ms, well 0.70 ms. Part-cache hits 2086/2467 (watchtower), 3773/4190 (well). Peak RSS 106 MB.
Leaf render v2 per child: watchtower 0.90 ms, well 0.47 ms.

**Verdict: STOP C FAIL at the 10 % share** (best worse-model trunk nano5 p48 316.5/s vs 595 = 53 %). Also **below the 20 % pass
bar** (328 = 298 + 10 % margin): 316.5 (p48) / 295.5 (p96). Gain over run 4: +7 % (p48 295.1 -> 316.5).
Where the watchtower time goes (3.16 ms per child): build 1.49 (of which width-clamp bisections 0.94) · render .90 · head .30 ·
trunk/K .20 · canvas/K .16 · rgb .09. The non-clamped build mean is 0.60 ms: the D22 clamp on too-wide inset/bevel widths is the
single largest leaf cost.
