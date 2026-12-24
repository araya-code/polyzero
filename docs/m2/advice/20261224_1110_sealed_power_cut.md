FINAL (Opus) — sealed rerun killed by a power cut in S4 pass 17 (question q_sealed_power_cut.md), 24 Dec 2026
Ruling: RERUN NOW with the unchanged command, after the checks below. Keep the partial dir (mv, no --restart). No code change.

1. Allowed under D60 ("runs once") and R1. The killed run published nothing and its held evaluation did not finish. The 23 Dec FINAL
   counts the single run as one COMPLETED held evaluation. Nothing changes after seeing the counts: same pinned tree 1bf63f5,
   state 86604e2, contamination code e9b9642, inputs, seeds and command. Pre-registered: the rerun's result is the only result,
   and nothing from the killed run is ever used. The determinism check (3) closes the "rerun for a different draw" loophole.
2. Commit 375e42a does not matter, and neither will this ruling, the D60c row or HANDOFF: all are docs. The driver checks the state
   file bytes (at the start and again at I7), the gen_contamination.py sha, the pinned tree (HEAD 1bf63f5, clean) and the input shas.
   It does not pin ROOT HEAD, but its child processes import ROOT polyzero/, so ROOT code must equal b57d7d3. Checked:
   `git diff --name-only b57d7d3 HEAD` lists only the question file. The senior commits all docs BEFORE Arjun starts. From the start
   of the run to its end: no commit or merge into this checkout.
3. Determinism check. The reference is the killed log's 4 "generator family" lines plus the "pass 1".."pass 16" lines: 20 lines,
   sha256 c181fd3615d9a706e3b9ac9ab634de1a60c46f635c30d689cd0b46285d367636. Stage and heartbeat lines carry timings and are not
   compared. The rerun's first 20 such lines must be byte-identical; diff once "pass 16" or "loop stop" appears.
   On a mismatch: do NOT kill the run (killing gains nothing, and the I1-I7 lines help). QUARANTINE the release: no manifest freeze,
   no D59a gate run on it, no training, no further run. Write q_sealed_nondeterminism.md (the first differing line; it is allowlisted).
   Diagnose on public or fake data only: rehearsal B twice, seen-mode contamination twice, topup builder twice. Never open out/sealed.
4. Power guard. No resume feature. A driver change would need a new review, tests and a rehearsal, and resuming after a crash
   risks half-written files, all for a ~2 h job. Use a UPS or inverter if one exists, and run no other heavy job. S0 re-checks
   every input sha and the pinned tree, so if the unclean shutdown damaged an input, S0 refuses (then stop and ask).
   Pre-registered: if power fails again, Arjun repeats this procedure with suffix _2 or _3. A power failure means a new boot in
   `journalctl --list-boots` and a log with neither "FAILED at" nor "final programs". Every killed log's lines must match the start
   of the next run's lines. Up to 2 more power kills need no new question. Stop and ask on a "FAILED at" line, a kill without
   a power failure, a mismatch, or a 3rd power kill.

Arjun's commands, in /home/arjun/polyzero-m2 (only after the senior has committed this ruling, D60c and HANDOFF):
  systemctl --user list-units 'pz-*' --state=active --no-legend   # must print nothing (else: systemctl --user stop <unit>)
  git status --short                                               # must print nothing
  git diff --name-only b57d7d3 HEAD -- ':!docs/m2/advice' ':!docs/HANDOFF.md' ':!docs/DECISIONS.md' ':!docs/m2/ADVISOR_QUEUE.md'  # must print nothing
  cp out/ops/sealed_run.log out/ops/sealed_run_killed_20261224.log
  grep -E '^(generator family |pass )' out/ops/sealed_run_killed_20261224.log | sha256sum   # must be c181fd36...5d367636
  mv out/sealed/dataset_v0 out/sealed/failed_20261224_power
  test ! -e out/sealed/dataset_v0 && test ! -e out/dataset_v0/final && echo READY
  CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 OMP_NUM_THREADS=1 setsid nohup /home/arjun/polyzero/.venv/bin/python scripts/dataset_v0_sealed.py --pinned /home/arjun/polyzero-dsrun --public out/dataset_v0 --seen-drops out/contam_v0 --state docs/m2/step6/pre_held_state.json --folders targets/h1 targets/h2 --sealed-dir out/sealed/dataset_v0 --release out/dataset_v0/final --contam-workers 14 --topup-workers 8 > out/ops/sealed_run.log 2>&1 < /dev/null &
Check (Arjun or the senior, counts only) once "pass 16" or "loop stop" is in the log:
  diff <(grep -E '^(generator family |pass )' out/ops/sealed_run_killed_20261224.log) <(grep -E '^(generator family |pass )' out/ops/sealed_run.log | head -20) && echo MATCH

D60c (DECISIONS.md, under D60b): **D60c (24 Dec 2026, record, not a rule change; FINAL docs/m2/advice/20261224_1110_sealed_power_cut.md):** a power cut (~10:50) killed the D60b sealed rerun in S4 pass 17; nothing was published. It was not a completed held evaluation. Rerun the identical pipeline (ROOT code = b57d7d3, state pins unchanged); the partial dir is kept as out/sealed/failed_20261224_power. Pre-registered: the rerun's result is the only result. Its S3 family lines and pass 1-16 lines must match the killed run's (sha256 c181fd36...5d367636); otherwise the release is quarantined (no freeze, no training) until a FINAL ruling. Up to 2 more power kills: same procedure, no new question.
