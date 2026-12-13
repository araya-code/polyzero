# D44 byte check and dish diagnosis (13 Dec 2026, native Linux, Ryzen 9 5950X, clocks lifted, GPU hidden)

Reference compared: Windows CPU-16 partial reference `docs/m1_8/d43_ref_partial/m1v2` (py 3.12.10, torch 2.15.0+rocm10.2.0, d6c33ca; same polyzero/ tree).

| run | python | torch | numpy | threads | kite | dish | burger |
|---|---|---|---|---|---|---|---|
| Windows reference | 3.12.10 | 2.15.0+rocm10.2.0 | 2.5.5 | 16 (8, 32 identical) | .9835/3037 | **.8894/3944** | .9444/3298 |
| linux16_check | 3.14.4 | 2.14.1+rocm7.2 | 2.5.5 | 16 | = (byte-identical) | .8882/3764 | = (byte-identical) |
| linux16_check_rerun | 3.14.4 | 2.14.1+rocm7.2 | 2.5.5 | 16 | | .8882/3764 (= first run, byte-identical) | |
| linux16_check_cpu215 | 3.14.4 | 2.15.0+cpu | 2.5.5 | 16 | | .8882/3764 (byte-identical to 2.14.1) | |
| diag_dish_py311 | 3.11.15 | 2.15.0+cpu | 2.4.6 | 16 | | .8882/3764 | |
| diag_dish_cpu4 | 3.14.4 | 2.14.1+rocm7.2 | 2.5.5 | 4 | | .8882/3764 | |

Dish: identical evals in start/refine/prune/additions (1/1800/25/402); the split is in the final phase, stage E (enumerate_fields 651 evals on Windows vs 471 on Linux), then final 1703 vs 1523 evals.
Conclusion: deterministic on each OS, invariant on Linux to Python, torch, numpy and thread count -> the difference is Windows vs Linux platform maths (MSVC/UCRT vs GCC/glibc builds of the stack; not traced to one function), not torch (advisor outcome-B steps 1-3 done; step 4: per-stage evals above; no tag; advisor + Arjun).
Wall times here are not idle timings (diagnostics ran 2 at a time).
