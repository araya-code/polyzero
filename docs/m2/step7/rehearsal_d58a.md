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

## policy_full (the 12 h run), 23 Dec 04:01 -> 21:58 with a power cut: PASS
Scratch worktree /home/arjun/polyzero-rehearse7 (branch wip/rehearse-step7: only a FAKE plan sha line; never merge).
- Power cut ~07:14 at step 38,360 (9.82M samples); resumed 13:13 from last.pt (canary tag "resume"), driver rc 0.
- Trainer clock: wall 40,584 s (limit 43,200; margin 2,616 s = 6 %), train_s 33,615, 35,072,000 samples, 7 epochs + 4.23M.
  Best exact val NLL 3.56158 at step 120,560 (of 137,000). Trainer VmHWM 5.45 GiB; unit peak 12.1 GB incl. page cache; swap 0.
  24 canaries ok (128/128 each), launch to end.
- After training the stage ran eval_step7 greedy (~32 min): seven: 0/7 non-zero; val_a512: mean fast IoU 0.0812, 464/512 zero.
  Zero reasons (val_a512): floating_part in ~290, coincident_faces 42, over_tri_budget alone 27,
  **IR-invalid 33: `ir:parts.ops(array).offset: must not be zero` 32, `too many ops` 1**; max_tokens 2.
  The IR-invalid outputs show a gap in polyzero/model/legality.py (zero linear-array offset and the per-part op cap are not
  masked). Question to the advisor: docs/m2/advice/q_legality_gap.md. Greedy numbers are a rehearsal observation, not a gate.

## D59a review (24 Dec 02:40, Opus)
Worker branch wip/legality-d59a (21f166a, Codex sol high). Opus read legality.py, samples.py, decode_v1.py, codec_freeze_v1.json and
scripts/check_d59a_gate.py in full; 20 new tests + test_codec_freeze pass; own extra mutation (drop the POSE slot in R-b's n) caught.
Greedy val_a512 with the new decoder on the rehearsal best.pt: `ir:` 0 (was 33). Rule C reverted (4 + 4 diffs outside the allowed move).
Senior recount on the FINAL code (C reverted), rehearsal release: programs 92,793, canaries 128, tokens_illegal 0, dec_tokens_illegal 0,
token_moves 0, unexpected diffs 0, canonical_diffs 0, canary_consumer_misses 0, bad_codec_out_of_scope 8 (oversize_model), rc 0.
APPROVED; merge waits until Arjun's sealed run has ended (FINAL 20261223_2240 item 8).

## labels (23 Dec 23:07 -> 24 Dec 08:48, 8 workers, unit pz-step7-labels): PASS
Forecast (500 rows, 2 siblings): 371 s -> predicted 61,265 s > 36,000 -> same_siblings 1 (rule label_siblings). Full run rc 0:
82,568 programs, 1,029,784 labels (ok 927,182; illegal 93,770 = 9.1 %; ValueError 6,851; KernelError 1,304; unshowable 677),
wall 34,446 s (stage limit 10 h x 3960 = 39,600 s; margin 13 %), cpu 273,379 s. Real run: 14 workers; check the margin again at the real forecast.
value_pre started 08:48.
