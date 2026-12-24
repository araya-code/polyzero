# Question: sealed run (D60/D60b rerun) killed by a power cut at S4 pass 16 — how to rerun?

## Evidence (out/ops/sealed_run.log, allowlisted counts only; no held content read)
Started 24 Dec ~09:10 at b57d7d3 (state re-pinned 86604e2, D60b). S0-S2 done; S3 done 1,962 s (per-family checked/dropped printed);
S4 topup loop passes 1-16 printed (new_rows 1198 -> 3, held_drops 381 -> 1; seen_drops 0 since pass 6); power failed ~10:50 during
pass 17 (last heartbeat S4 2756 s). PC rebooted 10:58. No process alive. out/dataset_v0/final does not exist (nothing published).
out/sealed/dataset_v0 holds the partial run (agents never open it). The checkout is clean at b57d7d3 (no commits since the start).
The driver has no resume; it refuses an existing --sealed-dir/--release unless --restart (which rmtree's both).

## Questions
1. Is a fresh rerun allowed under D60 ("runs once") / R1, given the killed run completed S3 and 16 topup passes (printed only
   allowlisted aggregate lines) but published nothing? The pipeline is deterministic (same pinned commit, inputs, seeds), so a rerun
   should reproduce the same drops; nothing is changed after seeing the counts.
2. Keep the partial dir for audit (Arjun: `mv out/sealed/dataset_v0 out/sealed/failed_20261224_power`) or `--restart`?
3. Should the rerun print-check that passes 1-16 repeat the same lines (a determinism check that uses only already-printed counts)?
4. Power cuts are frequent here (07:14 on 23 Dec, ~10:50 on 24 Dec). Any guard (e.g. run when power is stable; UPS) or a driver
   resume feature worth adding before the rerun, or rerun as is (~2-3 h)?
Recommendation: rerun as is now, keep the partial dir by mv, compare passes 1-16 lines to this log (must be identical, else stop
and ask), D60c record line; no code change.
