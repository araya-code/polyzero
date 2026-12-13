# Nano latency spike v0 (M2 step 3, 14 Dec 2026 ~04:30-05:00)

`scripts/nano_spike.py --threads 4` (native Linux, Ryzen 9 5950X, 4 threads, interop 1, GPU hidden, idle between gate
steps; torch 2.14.1 fp32 + dynamic int8 on Linear; random weights). Rows: `docs/m2/nano_spike_v0.jsonl`.
Target (D34 §3.4): Nano = the largest preset with **>= 400 whole leaves/s on CPU-4** at some batch <= 32.

**Result: no preset reaches it; the gap is ~4x, not tuning.**

| preset (params) | res | parts | fp32 e2e leaf/s (net only) | int8 e2e (net) |
|---|---|---|---|---|
| nano5 (5.3M)  | 64  | 48 | **92.7** (185) | 109.5 (266) |
| nano5         | 64  | 96 | 74.0 (123) | 93.2 (187) |
| nano5         | 128 | 48 | 67.7 (158) | 76.8 (218) |
| nano10 (10.6M)| 64  | 48 | 65.4 (101) | 82.4 (148) |
| nano15 (15.1M)| 64  | 48 | 54.5 (78)  | 69.4 (112) |

Leaf overhead outside the network (6-view render of a 15-part example + RGB/difference + one part encode):
**5.4 ms at 64 px, 8.5 ms at 128 px** -> caps a leaf at ~185/s (64 px) even with a free network.
int8 agreement on random weights (report only): min per-axis top-1 .93, value MAE .002.

**Why:** every leaf runs the full trunk over ~126 tokens (2 + parts + 64 canvas + 4 cond + 8 palette) and re-renders 6
views. **Options for STOP C (advisor + Arjun; none applied):**
1. Fewer canvas tokens (4x4 = 16 instead of 64) and 4 views instead of 6 for the leaf (full views only for the final
   score) -> cuts sequence ~2x and render ~1/3.
2. Incremental evaluation: cache the trunk over the unchanged prefix (parts are appended in order) and run only the
   new part token + summary through the last layers; render only the changed part into cached depth buffers.
3. Two-tier search: the Nano scores ~100 leaf/s with full fidelity and a much cheaper prior (policy-only, no canvas)
   orders expansions; or a batch-of-leaves value pass per expansion.
4. Lower the target: at ~90-110 leaf/s, 4000 leaves = ~40 s per prop on CPU-4 (M1 search uses ~3500 evals in
   100-350 s on CPU-16 today), so the learned search is still faster than the M1 search per eval.
Measure 1+2 in a second spike before the STOP C sizing; ORT rows (separate venv) may add ~1.3-2x on the network part
only.
