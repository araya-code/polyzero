# H2 rescore under Judge v1 — plan (waits for Arjun's sign-off; D48(1) rule (iv), D45 R7)
1. Worktree from tag h2-base on a new branch wip/h2-base-j1; cherry-pick ONLY the Judge v1 code: polyzero/judge/*,
   the judge/hidden config keys, polyzero/bench/m1_gate.py (row stamp + mixed-version refusal), the tests, and
   scripts/h2_verdict_changes.py. Tag h2-base-j1. Never open targets/h2.
2. v0 rescore first, on h2-base itself (copy of the rows/progs under polyzero-h2base/out, never read):
   `m1_gate --set h2 --rescore` -> 0 field differences, checked by scripts/rescore_cmp.py printing COUNTS only
   (its per-field lines name rows: run it with output reduced to the PASS/FAIL line).
3. v1 rescore on h2-base-j1 of the same copy.
0. FIRST (Arjun runs; Claude never opens targets/h2): `PYTHONHASHSEED=0 python scripts/h2_judge_readiness.py --folder targets/h2 > docs/m2/h2_baseline/judge_v1_readiness.txt` -> READINESS OK -> freeze; else STOP.
4. Claude reads only: `scripts/h2_verdict_changes.py --old <v0> --new <v1> --folder targets/h2`
   -> docs/m2/h2_baseline/rescore_j1_summary.txt (counts, marginal family/tier, C/E/N means/max), and
   `scripts/h2_aggregates.py` on the v1 rows (its GATE line = the v1-rescored baseline, a reported line only).
