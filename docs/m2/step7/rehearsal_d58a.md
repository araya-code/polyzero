# Step-7 rehearsal on the fake release (out/rehearsal_step7), D58a loader

Store: 82,568 programs, 4,522,277 positions (train 4,406,002, val_a 116,275), from the fake light release (rehearsal_d60b).

## Parity fp32, new packed loader (run 2, 22 Dec 07:47-09:08; killed at step 1040 by an ops mistake, not by the code)
| measure | target (D58a) | old dicts loader | packed loader |
|---|---|---|---|
| trainer VmHWM (eval events `vmhwm_kib`) | <= 8 GiB | ~30.5 GiB RAM+swap, OOM-killed at step 880 | 4.94 GiB (5,183,612 KiB) |
| unit peak, trainer + 4 canary workers (systemd MemoryPeak) | <= 12 GiB | OOM | 9.77 GiB, swap peak 0 |
| timed canaries | pass | launch only | launch, step440, step880: ok 128/128 each |
| wall - train per 40-step eval | - | 139.3 s | 138.1 s (no slowdown) |

Eval cost: e ~139 s per eval (116,275 val positions, ~836 positions/s forward only; train ~284 samples/s). Both are GPU-bound,
so there is no exact (same-bytes) speedup to take; e enters S via the amended point 4. One parity dtype run = 2000 steps
~ 8,700 s, so the full parity stage (fp32 + bf16) takes ~4.9 h.

Ops lesson: this coreutils `timeout` kills its child when `timeout` itself dies. Never kill a `timeout` wrapper to extend
a run; start long stages without a short wrapper timeout (run 3 has none).

## Run 3 (parity + plan, started 09:10, unit pz-step7-parity3)
Pending: parity/result.json (dtype, r, e) and plan.json / registration_table.md with S from the new formula.
