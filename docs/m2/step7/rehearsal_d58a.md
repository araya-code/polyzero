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

## Run 3 (parity + plan, 09:08-~12:00, unit pz-step7-parity3) - STOPPED on Arjun's request
fp32 run COMPLETE: 2000 steps, wall 8,779 s, train 1,790 s, exact val NLL 7.28196, canaries ok at launch/440/880/1320/1760/end.
bf16 run was mid-way when stopped; plan not reached. Kept in out/rehearsal_step7/parity_run3_stopped(.log).
Still open: the bf16 run, parity/result.json (dtype, r, e) and plan.json with S from the new formula.
To resume: drop the 'parity' key from out/rehearsal_step7/state.json (rehearsal only) and start
`systemd-run --user --unit=pz-step7-parity4 --collect -p MemoryMax=24G /home/arjun/polyzero-m2/out/rehearsal_step7/chain3.sh` (~5 h).
Optional: skip it; the memory targets are already proven and the real run checks parity/plan anyway.

## Run 4 (parity + plan, 22 Dec 23:15 - 23 Dec 03:59, unit pz-step7-parity4): PASS
- parity rc 0: fp32 val NLL 7.28196 (r 287.1 samples/s, e 139.08 s); bf16 val NLL 7.26571 (r 1024.0 samples/s, e 138.99 s).
  bf16 is within 1 % of fp32, so dtype = bf16. fp32 NLLs repeat run 3 exactly (deterministic).
- plan rc 0: S = 35,072,000 = floor256k(min(20P = 88.1M, 0.95 x (43,200 - 51 x 138.99) x 1024.02 = 35.13M)); checked by hand.
  Eval cost takes 7,089 s of the 43,200 s. subsets half/quarter/eighth 40215/20107/10053. plan sha 7ff296ea...
- Memory: trainer VmHWM fp32 4.93 GiB, bf16 5.40 GiB (<= 8). Unit MemoryPeak 12.4 GB = 11.6 GiB counted with file cache
  (about 3.1 GB of the unit's memory was reclaimable page cache of the store); anonymous memory ~4.8 GiB at the check; swap 0.
