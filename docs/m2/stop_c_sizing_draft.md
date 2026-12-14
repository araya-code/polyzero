# STOP C sizing: draft for the advisor (14 Dec 2026, written during the H2 baseline; nothing applied)

The plan sets Nano as "the largest trunk with ≥ 400 leaf evals/s on CPU-4". The advisor asked for that figure to be derived again from a budget, not lowered to fit the spike. This draft puts the measured inputs and a proposed derivation in one place for STOP C.

## Measured inputs
| quantity | value | source |
|---|---|---|
| Judge eval in the M1.8 builder, CPU-4 (wall / evals, whole build) | **0.062–0.073 s** (H1 slow-6), 0.067–0.133 s (pre-gate 2 slow-6) | docs/m1_8/h1_gate, pregate2 |
| Same on CPU-16 | 0.047 s mean (H1, 32 props) | docs/m1_8/h1_gate |
| Evals per tiny-budget build (M1.8) | mean 3173 (H1), budget 4000 | same |
| Nano leaf, prefix design (nano5, views 4, grid 4) | trunk 3.3–4.8 ms per expansion (shared); per valued child ~0.6 ms network + 2.66 ms non-network (render 1.9) | nano_spike_v1 run 1 |
| Same with batched-children render (spike) | render 0.45–0.9 ms per child, byte-identical; estimate **~2.0 ms per valued child, ~500/s** | run 2 |
| Codec length | ~21 tokens per program (the 45 + the 7) | M2 plan, codec draft |

## What the numbers say
1. **A Judge eval costs as much as 30–35 valued leaves.** On CPU-4 an eval is about 65 ms; a valued leaf is about 2–3.4 ms. The ARCHITECTURE_V2 §4 precondition (Judge ≤ 10 ms per eval) is far from met: refine with the Judge costs 20–30× more per step than the policy.
2. **Fast (small prop ≤ 30 s on CPU-4) is limited by the Judge, not by Nano.**
   - Greedy + value-checked K = 16 children per decision × ~21 decisions = **~340 leaves ≈ 1 s** at 300/s.
   - At about 65 ms per eval, the remaining ~29 s pays for only **~450 Judge evals**, about 1/7 of what M1.8 spends (3173).
   - So Fast stands or falls on how good the policy's proposal is and how few refine evals it needs, not on Nano speed.
3. **Standard (beam of B blockouts + refine)**:
   - B = 8 gives ~2,700 leaves, about 9 s at 300/s. The network time still fits.
   - Gate (b) asks for a mean wall of at most 1/3 of the baseline. The H2 baseline (12:20, docs/m2/h2_baseline) has wall mean **268.2 s** on CPU-16, so the bar is **~89 s** mean on CPU-16, which allows roughly 1,900 Judge evals at 0.047 s (CPU-16), about 60 % of M1.8's 3173.
4. **Deep / MCTS (≤ 5 min on CPU-4)** is where leaf/s binds. With half the time for network leaves (150 s):

   | leaf rate | leaves in 150 s |
   |---|---|
   | 100/s | 15k |
   | 300/s | 45k |
   | 500/s | 75k |

   The 400 figure matches a ~60k-leaf Deep budget, but no measured requirement says Deep needs 60k leaves.

## Proposed STOP C rule (for the advisor to set or change)
- **Nano bar = leaf/s ≥ leaves(Standard, B = 8, K = 16) ÷ network share of the Standard wall budget.**
  - Leaves(Standard) is about 2,700.
  - If the network share is 10 % of the ~89 s Standard mean on CPU-16 (H2 baseline 268.2 s ÷ 3), that is ~300 leaves/s on CPU-16; with the same CPU-16→CPU-4 factor as before (1.8–3.6×), the bar is about **85–170 valued children/s on CPU-4**. (With the earlier placeholder of 50 s it was 150–300/s.)
  - Both measured designs (prefix 296; full trunk 170) clear or meet it, and batched children (~500) clear it with room.
- **Deep leaf/s is report-only until M3**, when MCTS exists and its leaf budget can be measured instead of assumed.
- **Pick the trunk by the bar, then by quality.** nano10 costs only about 7 % in the prefix design (274 vs 296), so it is the likely pick if STOP D (Fast mean IoU ≥ .85) needs the capacity.
- **What matters more for M2 speed:** the Judge cost per refine eval on CPU-4, a separate speed backlog item (D30 caches, fewer parts varied per step). Fast is limited by refine evals, not by the network.

## Still to measure before STOP C
- 96 vs 48 part tokens (spike run 3, running from 12:22).
- The linear batched raster (per-child projection, padded; written, not yet run), with byte equality against separate calls.
- Real part-encoder cost (the D30-digest cache hit makes it near zero for parts already built).
