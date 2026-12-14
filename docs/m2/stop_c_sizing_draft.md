# STOP C sizing v2 (14 Dec 2026): pre-registered rule, advisor review applied

v1 (499ef8a, 08:54) proposed a Nano bar from the Standard leaf budget. The advisor (14 Dec ~12:45) rejected v1 as written: the CPU-16→CPU-4 factor was unsourced and pointed the wrong way, and B, K and the decision count were not pre-registered. v2 applies the advisor's changes 1–9. It is frozen in DECISIONS **D47**. STOP C itself is applied only after D_mean has been measured on the pilot generators (after step 4).

## Measured inputs (unchanged from v1)
| quantity | value | source |
|---|---|---|
| **Builder wall per eval** (whole M1.8 build wall ÷ evals; not the Judge's own cost), CPU-4 | 0.062–0.073 s (H1 slow-6), 0.067–0.133 s (pre-gate 2 slow-6) | docs/m1_8/h1_gate, pregate2 |
| Same, CPU-16 | 0.047 s mean (H1, 32 props) | docs/m1_8/h1_gate |
| Evals per tiny-budget build (M1.8) | mean 3173 (H1), budget 4000 | same |
| H2 baseline wall mean, CPU-16 | 268.2 s → gate (b) bar **89.4 s** | docs/m2/h2_baseline |
| Nano leaf, prefix design | runs 1–3 | docs/m2/nano_spike_v1.md |

## The rule (D47)
1. **Bar (CPU-16 requirement, measured on CPU-4, no CPU factor):**
   `bar = B · K · D_mean ÷ (share · 89.4 s)` valued leaves/s, end to end, measured on **CPU-4**. Nano on 16 threads is no slower than on 4, so checking a CPU-16 requirement on CPU-4 is conservative.
2. **B = 8, K = 16** (committed in v1 at 08:54, before run 3). **D_mean** = mean decisions per program over the gate's budget mix (tiny 20 / small 20 / medium 8), measured on the pilot generators' output + the 7 (never H1/H2, never the 45 alone). If step 8 uses a larger B·K, the bar is recomputed **upward only**.
3. **share = 10 %** of the gate (b) wall goes to the network. Reason: network time is pure overhead against ablation (c), which has the same eval budget; refine keeps ≥ 90 % of the (b) wall, about (0.9 · 89.4) / 0.047 ≈ 1,700 evals on CPU-16. Sensitivity reported at 5 / 10 / 20 %. *Pending Arjun's sign-off as a product trade-off (refine budget vs policy).*
   - Example (not the bar): with D_mean = 21 (the 45 + 7, mostly tiny), bar = 2,688 / 8.94 ≈ **301/s**; at 5 % ≈ 601/s; at 20 % ≈ 150/s.
4. **A "leaf"** = build miss + batched render + diff + part encode + network + trunk amortised at **K = 16** (not K 32), fp32, CPU-4, measured on the **well and the watchtower**; the **worse of the two** counts.
5. **400 leaf/s stays as the recorded M3 entry bar for Deep/MCTS.** It may be re-derived only from a measured MCTS leaf budget that is fixed before Nano is measured again. *Whether the M2 bar may differ from the plan's "≥ 400" is a plan amendment: pending Arjun.*
6. **Trunk choice = the plan's rule: the largest trunk that meets the bar.** No "then by quality" at STOP C (random weights; STOP D decides quality). nano15 is in the plan but was not measured in v1: it is measured in run 4 under this rule (CPU-4, 48 tokens, views 4, grid 4).
7. **Builder wall per eval** is a separate pre-registered STOP C item: **report + feasibility check, not a pass bar** (≤ 10 ms is the §3.2 target before v0.1, i.e. M5). STOP C records s/eval on CPU-4 and CPU-16 at the frozen judge_version on a fixed set (the 7 + the H1 slow-6) and the refine-eval allowance `(1 − share) · 89.4 / s_eval`. Step 8 eval budgets must fit inside that allowance.
8. 48 vs 96 part tokens: decided at STOP C on the leaf of item 4 (run 3: valued/s differs 1–5 %; the network-only rate 2×).

## Where the measured designs stand (for orientation only; the bar waits for D_mean)
- Prefix design, per-child render, K 16, fp32, 48 tokens (run 3): well 289 (nano5) / 274 (nano10); **watchtower 153 / 148**, the worse case, held down by its 3.5 ms build miss.
- Batched render is byte-identical (12/12) and cuts render to 0.33–0.87 ms per child, but it is not yet inside the leaf loop. The leaf of item 4 needs it there before STOP C is measured.
- So under the 10 % example (~301/s) neither trunk passes on the watchtower today. The levers are the watchtower build miss (D30 cache / cheaper rebuild of one part) and batched render in the leaf, not the network.

## Still to measure before STOP C
- D_mean on the pilot generators (after step 4).
- Run 4: nano15, and the leaf of item 4 with batched render inside the loop (well + watchtower, K 16, 48 and 96 tokens).
- Builder wall per eval on the fixed set (item 7).
- Real part-encoder cost (the D30-digest cache hit makes it near zero for parts already built).
