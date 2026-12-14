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
