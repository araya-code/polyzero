FINAL (Opus) — D60c sealed rerun stopped by Arjun in S3 (question q_sealed_user_kill.md), 24 Dec 2026 11:25 IST
Ruling: RERUN after Arjun's hour with the D60c procedure, suffix _kill. Kill the orphan first (0). No code change. D59a merges AFTER the run.
0. ORPHAN (seen 11:23). The SIGTERM did not stop the run. The driver starts each child with start_new_session=True and has no
   SIGTERM handler. So the held gen_contamination child (PID = SID 14290, 14 workers at 100 % CPU, load 14) is still running and
   writing under out/sealed/dataset_v0 by absolute path. If left alone, it would also write into the rerun's dir, which has the same name.
   Senior, now: `pkill -TERM -s 14290`; 15 s later `pkill -KILL -s 14290`; then `pgrep -s 14290 || echo GONE`. Its output goes only
   to sealed logs (its parent is dead), so nothing was seen. Its dir is quarantined by the mv below.
1. A rerun is allowed and this was not a look: no family/pass line, no held count, nothing published (same R1 reasoning as the 1110
   ruling). journalctl shows no new boot (boot 0 started 10:58), so this was a deliberate stop. It does NOT use the power-kill budget (2 left).
   The reference stays the first killed log (c181fd36...5d367636). killed2 has no lines that are compared.
2. D59a: do NOT merge before the run. The ROOT modules the run imports (gen_contamination -> nano_spike_v1 -> polyzero.model.brain/leaf,
   and the driver's I6 `polyzero.model.inputs`) are 36 polyzero modules, including model.{actions,brain,inputs,leaf,normal_form}.
   D59a touches none of them (legality, samples, decode_v1, codec_freeze_v1.json, check script, tests), so the row's "unaffected" holds.
   But D60c pins ROOT code = b57d7d3, and Arjun's diff check enforces it. Changing a pre-registered pin in the middle of the
   protocol gains nothing: the D59a gate needs `final`, which only this run produces. Merge after the release and the MATCH, then gate.
   Branch work in its own worktree may go on (no heavy jobs while the run is going).
3. Guards (pre-registered). Start only with >= 3 h of free PC (last run: S3 1962 s, S4 > 2756 s at pass 16). Light use during the run
   is fine: load does not change bytes. To stop a run on purpose: `kill -INT <driver PID>` (the driver kills the child session itself and
   prints "FAILED at <stage>: KeyboardInterrupt"). 30 s later the ps line below must print nothing. If it does not,
   `pkill -KILL -s <SID>` for each SID it shows. One more deliberate stop before the first "generator family" line needs no
   question (suffix _kill2, its KeyboardInterrupt line is not a verdict). Any other deliberate stop = stop and ask.
   A driver SIGTERM fix would change ROOT code: it is step-8 work, not now.
Arjun's commands, in /home/arjun/polyzero-m2, after the senior has printed GONE and committed this ruling, D60d and HANDOFF:
  systemctl --user list-units 'pz-*' --state=active --no-legend          # must print nothing
  ps -eo sid,pid,args | grep -E '[s]cripts/(dataset_v0_sealed|gen_contamination|build_dataset_v0)\.py'   # must print nothing
  cat /proc/loadavg                                                       # first number < 2
  git status --short                                                      # must print nothing
  git diff --name-only b57d7d3 HEAD -- ':!docs/m2/advice' ':!docs/HANDOFF.md' ':!docs/DECISIONS.md' ':!docs/m2/ADVISOR_QUEUE.md'  # nothing
  grep -E '^(generator family |pass )' out/ops/sealed_run_killed_20261224.log | sha256sum   # must be c181fd36...5d367636
  mv out/sealed/dataset_v0 out/sealed/failed_20261224_kill
  test ! -e out/sealed/dataset_v0 && test ! -e out/dataset_v0/final && echo READY
  then the identical start command from 20261224_1110 (setsid nohup ... > out/ops/sealed_run.log). Senior: attach watchdog.sh to log + PID.
Check at "pass 16" or "loop stop": the 1110 diff (killed log 1 vs the first 20 compared lines) must print MATCH. A mismatch = quarantine (1110, item 3).
D60d (DECISIONS.md, under D60c): **D60d (24 Dec 2026, record, not a rule change; FINAL docs/m2/advice/20261224_1125_sealed_user_kill.md):** Arjun deliberately stopped the D60c rerun in S3 (~11:22). No family/pass line or held count was printed and nothing was published: not a held evaluation, not a power kill (the budget of 2 is unchanged). The SIGTERM left the held contamination child (its own session) running; it was killed before the move. Rerun = D60c procedure, partial dir out/sealed/failed_20261224_kill, reference unchanged (c181fd36). D59a merges after the release (ROOT code stays b57d7d3). Pre-registered: a run is stopped only with kill -INT + session check; one more deliberate stop before the first family line needs no question; any other = stop and ask.
