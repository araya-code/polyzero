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
