# Question: sealed rerun (D60c) stopped by Arjun during S3 — rerun procedure; may D59a merge first?

## Evidence (allowlisted log lines only)
D60c rerun started ~11:06 (PID 14285) at 97bd60a. Log: S0, S1, S2 done 0 s; "stage S3 start"; no S3 family line, no pass line, no FAILED line.
At ~11:22 Arjun chose (asked explicitly, warned) to kill it: he needs the PC for ~1 h and will rerun after. Senior sent SIGTERM to the
process group; all processes gone; out/dataset_v0/final absent. Log saved as out/ops/sealed_run_killed2_20261224.log.
D60c listed "a kill without a power failure" as stop-and-ask. No held count was printed by this run.

## Questions
1. Rerun allowed with the D60c procedure (suffix _2: mv out/sealed/dataset_v0 out/sealed/failed_20261224_kill; reference stays the first
   killed log; c181fd36 check unchanged)? Does this count toward the "2 more power kills" budget?
2. May the approved D59a branch (wip/legality-d59a, 21f166a: polyzero/legality.py, samples.py, decode_v1.py, codec_freeze_v1.json,
   scripts/check_d59a_gate.py, tests) be merged BEFORE the rerun? D59a row says "the sealed run (pinned 1bf63f5) is unaffected", but
   D60c says ROOT code must equal b57d7d3 because the driver's children import ROOT polyzero/. Recommendation: no — merge after the run.
3. Any guard against future user kills (e.g. Arjun starts it only when the PC is free for 3 h)?
