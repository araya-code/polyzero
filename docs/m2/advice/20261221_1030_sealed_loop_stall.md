FINAL (Claude Opus 5.5, advisor, 21 Dec 2026) — ruling on docs/m2/advice/q_sealed_loop_stall.md

Verdict: Option A, amended with an I4 shadow check. MAX_PASSES stays 40. Touch only scripts/dataset_v0_sealed.py + tests/test_dataset_v0_sealed.py.
1. Loop stop, decided only after pass k's seen+held checks: 0 drops -> stop `converged`; drops and k == max_passes -> stop `max_passes` (exit 0).
   No topup after the last check. One line right after the last pass line: `loop stop converged|max_passes`.
2. `--max-passes N` (int, default 40; N < 1 -> sanitized arg error). Release key `contamination_max_passes` = N. Freeze ruling requires 40.
3. I5 = "the loop ended on a checked pass": PASS for both stops; the after-40 FAIL path is removed.
4. I4: every train cell count <= quota and (count == quota or stream >= 5 x quota). Exception only when stop == max_passes: a cell may be below
   quota before the cap iff the shadow check passes: copy work/{candidates.jsonl, canaries.jsonl, candidates_meta.json, topup.jsonl} to
   SEALED/i4_shadow/, run pinned `final --out SEALED/i4_shadow` with all drop files EXCEPT the last pass's two (sealed_seen_drop_N,
   sealed_held_drop_{N+1}); require every cell in the shadow `shortfall` to have stream >= 5 x quota. (Proves the shortfall is only from
   last-pass drops; exact under cross-cell duplicate cascades. No row-count bound instead.) Subprocess output to SEALED/logs; stdout only `check I4 PASS|FAIL`.
5. Release `shortfall` stays the builder's {quota, got}. No per-cell reason in the release (cap vs loop_max is a per-cell held signal);
   per-cell reasons only in SEALED/loop_stop.json. Add `contamination_loop_stop`, `contamination_max_passes` to RELEASE_KEYS.
6. Stdout allowlist adds only `^loop stop (converged|max_passes)$`.
Leak: nothing new (derivable from pass lines + contamination_passes); shadow outputs sealed; I1 still proves every ok row has both verdicts.
Tests (each fails on the named mutation): (a) replace test_sealed_fails_after_40_nonconverging_passes: stubs drop every pass, --max-passes 3
-> 3 pass lines, `loop stop max_passes`, all PASS, release, keys max_passes/3. (b) max stop + stub topup leaves a cell short with no last-pass drop
-> I4 FAIL, no release (mutation: skip shadow). (c) converged stop + cell short before cap -> I4 FAIL (mutation: exception also for converged).
(d) max stop: topup calls == passes (mutation: one extra topup -> I1 FAIL). (e) --max-passes 0 -> sanitized error; default 40 recorded.
(f) allowlist: `loop stop max_passes` ok; `loop stop max_passes cells 3` fails.
Verification: pytest test_dataset_v0 + test_dataset_v0_sealed; rehearsal A' (scratch, --max-passes 3) hits max_passes, all PASS, < 1 h;
rehearsal B still PASS; Opus reads the diff in full before Arjun gets the command.
