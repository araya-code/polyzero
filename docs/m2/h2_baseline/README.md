# H2 baseline (14 Dec 2026), aggregates only

- Builder: tag `h2-base` (50bb900) = `m1.8` + one bench-only commit (D45). Checks (i)-(v) PASS before the run (out/h2_baseline/checks on wip/h2-base, not committed).
- Run: `m1_gate --set h2 --export --resume --threads 16`, native Linux CPU-16, GPU hidden, PYTHONHASHSEED=0, systemd-inhibit. Pregate header: `tag=h2-base dirty=False threads=16 cuda=False blender=Blender 4.5.17 hashseed=0`.
- Start 08:43:16, rows complete 12:20 (+05:30); one launch that ran (the first launch refused at its own guard before any row, see D45). No interruption; the output dir was empty at start, so `--resume` resumed nothing.
- Isolation (D45 R7): nothing under targets/h2 or the run's rows/log body was opened. `summary.txt` is the `scripts/h2_aggregates.py` output, copied verbatim.
- Raw evidence stays on the PC: `/home/arjun/polyzero-h2base/out/h2_baseline/SHA256SUMS` (251 lines, sha256 ee6d58ef4d5a540e9a0c495e5f8b36bde12945b1f4117d5052b11576dc36e6e6).

## Result
- reach 43/48, ID 47/48 (union gallery), 48/48 own set; CLOCK 0; gate failures 2; export failures 0; over 600 s: 3.
- wall mean 268.2 s, median 227.1 s, max 893.8 s.
- The gate verdict line says KILL for the baseline builder itself (gate failures and >600 s rows). That is a fact about m1.8 on H2, not a decision: the baseline is the yardstick for the M2 policy.
- Pre-registered ID bar for the policy, gate (a): min(44, baseline ID - 1) = **44**.
- Speed reference for the policy and STOP C: baseline wall mean **268.2 s** (CPU-16).
