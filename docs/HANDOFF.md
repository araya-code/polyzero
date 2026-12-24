# PolyZero — HANDOFF

**Project:** PolyZero — an open-source, AlphaZero-style AI that builds clean, flat-coloured low-poly 3D models in Blender from a text prompt or image, and improves itself by search + self-play. Owner: Arjun (Sharv Studio). Licence: Apache-2.0.
**North star (Arjun + Claude's shared plan, Claude's design):** the best untextured, flat-coloured low-poly 3D model maker — better than Claude and every market tool (Meshy, Tripo, …) in this one niche, hard to beat there — running locally on any PC (D29). Judge every change by: does it make the low-poly output better, or keep it running on any PC?
**Design doc (source of truth):** https://claude.ai/artifact/ENcKRehCa5bUKSQ8quniTt (key parts copied into IMPLEMENTATION.md).

## RESUME HERE (16 Dec 15:40, Claude Opus 5.5, senior thread in T3 Code) — START HERE
Start prompt: docs/START_PROMPT.md. Senior loop: docs/DELEGATION.md; its **Token order** is strict (Arjun): Opus is the last
model to run out; Codex and Gemini do the work and the first review; Sonnet only when both cannot, one at a time. PC fully
ours until Arjun says he is using it: up to 6 workers / 5 CPU-4 jobs. wip/m2 is pushed to origin after every merge.

**24 Dec 11:30 (Opus): ARJUN — SEALED RERUN CLEARED AGAIN (after your 11:22 stop).** FINAL docs/m2/advice/20261224_1125_sealed_user_kill.md
(D60d). The orphan held child was killed (GONE). Start only with >= 3 h of free PC and load < 2. Exact commands: that file (move the partial
dir to out/sealed/failed_20261224_kill), then the unchanged start command from docs/m2/advice/20261224_1110_sealed_power_cut.md. To stop on
purpose: kill -INT <driver PID>, then the ps session check. No commit/merge into this checkout while it runs; D59a merges after the release.

(superseded) **24 Dec 11:10 (Opus): ARJUN — SEALED RERUN AFTER THE POWER CUT IS CLEARED.** The 09:10 run died in the ~10:50 power cut at S4
pass 17; nothing was published. FINAL docs/m2/advice/20261224_1110_sealed_power_cut.md (D60c): rerun the identical command; keep the
partial dir; the rerun's S3 family + pass 1-16 lines must match the killed log (else quarantine and ask). Arjun's exact commands are in
that file. From the start of the run to its end: NO commit or merge into this checkout. The 24 Dec 02:45 block's after-run steps hold.

(superseded) **24 Dec 02:45 (Opus, night):** D59a legality worker APPROVED by Opus (review + clean senior recount: docs/m2/step7/rehearsal_d58a.md);
branch wip/legality-d59a (21f166a) waits, unmerged, until the sealed run ends. Night job: step-7 rehearsal labels (unit pz-step7-labels).
The sealed rerun steps below are unchanged; `git log -1` must show THIS commit (message starts with "HANDOFF").

(superseded) **23 Dec 23:15 (Opus): ARJUN — SEALED RERUN IS CLEARED.** The first attempt (22:28) failed at S3 before any held prop was read:
targets/h1 has no families.yaml by design (not a look; FINAL docs/m2/advice/20261223_2240_h1_families.md, D60b). Fixed in e9b9642
(tests mutation-checked), state re-pinned in 86604e2, rehearsal B3 PASS (same programs sha as B). In /home/arjun/polyzero-m2 run:
  systemctl --user stop pz-step7-labels   # senior's night rehearsal job, if still running
  git status --short                     # must print nothing
  git log -1 --oneline                   # must be the newest commit whose message starts with "HANDOFF"
  mv out/sealed/dataset_v0 out/sealed/failed_20261223_s3
  test ! -e out/sealed/dataset_v0 && test ! -e out/dataset_v0/final && echo READY
  then the unchanged sealed command (21 Dec 05:05 block below). From then until it ends: NO commit or merge into this checkout
  (the driver re-checks shas at I7). The D59a worker (legality) may finish meanwhile: its merge waits for the run's end.
After the run: senior reads out/ops/sealed_run.log (counts only), check_programs_manifest, D59a merge + scripts/check_d59a_gate.py on
final + canaries, manifest-freeze FINAL, stores at/after D59a. Push still DENIED (403): Arjun fixes the GitHub login.

(superseded) **23 Dec 22:40 (Opus):** policy_full rehearsal PASS (trainer clock 40,584 s of 43,200; crash-resume after the power cut worked; 24 canaries ok;
docs/m2/step7/rehearsal_d58a.md). Its greedy eval found a legality gap (33/512 IR-invalid outputs). FINAL D59a (docs/m2/advice/20261223_2215_legality_gap.md,
row in DECISIONS): legality amendment + gate on final before the manifest freeze. Worker Codex sol high on docs/m2/tasks/legality_d59a.md (branch
wip/legality-d59a, T3 delegate) -> Opus reads the full diff -> merge ONLY when no sealed run is alive. Arjun's sealed run does NOT wait (pinned 1bf63f5);
while it runs, merge nothing into this checkout. After it: check_programs_manifest, scripts/check_d59a_gate.py on final + canaries, manifest-freeze FINAL,
stores at/after the D59a commit. Delete worktree /home/arjun/polyzero-rehearse7 + branch wip/rehearse-step7 (fake plan sha) when no longer needed.
Push still DENIED (403); commits wait locally.

(superseded) **23 Dec 13:20 (Opus):** The PC lost power at ~07:14 (journal ends abruptly; boot 13:11). policy_full rehearsal had reached step 38,360
(9.82M of 35.07M samples, canaries ok, trainer 5.4 GiB). RESUMED from last.pt as unit pz-step7-full2 (PID in out/ops/senior_jobs.txt), which
also rehearses crash-resume; expected end ~21:30. Everything else as in the 04:05 block below.

(superseded) **23 Dec 04:05 (Opus, night work):** Rehearsal run 4 PASS: parity (bf16 chosen, r 1024/s, e 139 s) + plan (S = 35,072,000 by the
D58a formula, hand-checked); docs/m2/step7/rehearsal_d58a.md. Now rehearsing policy_full (the 12 h budget run; expected ~11.5 h,
ends ~15:35) as unit pz-step7-full from a scratch worktree /home/arjun/polyzero-rehearse7 on branch wip/rehearse-step7, whose only
commit adds a FAKE plan sha to the registration doc: NEVER MERGE IT; delete branch + worktree after. Push to origin is DENIED (403:
the saved GitHub login is now account arjunsinghmehrsort-cell); commits wait locally until Arjun fixes access. Sealed command still
CLEARED (first `systemctl --user stop pz-step7-full`).

(superseded) **22 Dec 23:15 (Opus, night work):** Rehearsal run 4 (parity + plan, unit pz-step7-parity4, ~5 h, PID in out/ops/senior_jobs.txt) started to
finish the plan-stage check. Sealed command NOT yet run; it is still CLEARED (first `systemctl --user stop pz-step7-parity4`).

(superseded) **22 Dec 12:00 (Opus): PAUSED on Arjun's request.** D58a loader merged; memory targets met (trainer 4.94 GiB, +canaries
9.77 GiB, docs/m2/step7/rehearsal_d58a.md). Rehearsal run 3: fp32 parity complete (8,779 s), stopped during bf16; plan not reached. Resume command
in that note (~5 h, optional). NEXT REAL STEP: Arjun runs the sealed command (05:05 block below), then the senior reads out/ops/sealed_run.log
(counts only), runs check_programs_manifest on out/dataset_v0/final, asks the advisor for the manifest-freeze FINAL, then real_step7 from a pinned worktree.

(superseded) **22 Dec 09:15 (Opus):** D58a memory targets MET on the rehearsal store: trainer VmHWM 4.94 GiB (<= 8), trainer + 4 canary workers 9.77 GiB
(<= 12), swap 0, canaries ok at launch/440/880, eval speed unchanged (docs/m2/step7/rehearsal_d58a.md). Run 2 was lost at step 1040 to an ops
mistake (killing its `timeout` wrapper also kills the child). Run 3 (parity + plan, no wrapper timeout) runs as unit pz-step7-parity3 (~5 h, PID in
out/ops/senior_jobs.txt). Next: check parity/result.json + plan.json. Sealed command still CLEARED; first `systemctl --user stop pz-step7-parity3`.

(superseded) **22 Dec 07:55 (Opus):** D58a loader MERGED (6f48a42; Opus read the diff, 122 related tests pass, 3 own mutations caught). Rehearsal parity rerun
with the new loader (systemd unit pz-step7-parity2, MemoryMax 24G, PID in out/ops/senior_jobs.txt): trainer 3.8 GB at start (was 25.7 GB). Old OOM
run kept as out/rehearsal_step7/parity_old_oom*. Sealed command still CLEARED (stop this unit first: `systemctl --user stop pz-step7-parity2`).
Arjun's rule: heavy jobs under `systemd-run --user -p MemoryMax=24G`.

(superseded) **22 Dec 06:30 (Opus):** Sealed command still CLEARED (nothing heavy running now). Step-7 rehearsal on a fake release (out/rehearsal_step7, keep it:
its store is the test bed): check PASS (0 errors), stores PASS (78 min, 82,568 programs), parity fp32 OOM-KILLED at step 880 (trainer ~30.5 GiB
RAM+swap). FINAL D58a (docs/m2/advice/20261222_0620_step7_ram.md): exact low-RAM loader + registration point 4 amended (eval cost e in S).
Worker Codex sol high: task docs/m2/tasks/step7_loader_ram.md, branch wip/step7-loader-ram -> Opus full review -> parity rerun on the rehearsal store
(target trainer <= 8 GiB, + canaries <= 12 GiB) AFTER Arjun's sealed run. No real step-7 stage before that merge.

(superseded) **22 Dec 01:45 (Opus): THE SEALED COMMAND IS CLEARED. Arjun: run it (command in the 05:05 block below, unchanged).** First stop the senior's step-7 rehearsal chain if alive (PID in out/ops/senior_jobs.txt; scratch only: out/rehearsal_d60b, out/rehearsal_step7).
Rehearsal A' PASS: 2 passes, `loop stop max_passes`, I4 shadow PASS, I1-I7 PASS, release published (docs/m2/step6/candidates_v0_result.md).
After it: senior reads out/ops/sealed_run.log, check_programs_manifest on out/dataset_v0/final, advisor FINAL for the manifest freeze, then real_step7.

(superseded) **21 Dec 21:40 (Opus, night work):** D60a fix merged (a8864f3 + guard 6ca3272). Rehearsal B2 PASS (same programs sha as B, `loop stop converged`).
PC rebooted 21:32 (scratch lost). Rehearsal A' restarted in out/rehearsal_d60 (`--max-passes 2`, PID in out/ops/senior_jobs.txt, ~3 h). When it shows
`loop stop max_passes` + I1-I7 PASS: delete out/rehearsal_d60, and the sealed command below is valid. Until then DO NOT RUN IT.

(superseded) **21 Dec 10:40 (Opus): DO NOT RUN THE SEALED COMMAND YET.** Rehearsal A (heavy fake held) showed the topup loop can stall at ~2 rows/pass and
would FAIL at pass 40 (I5) with nothing published. FINAL ruling D60a (docs/m2/advice/20261221_1030_sealed_loop_stall.md): max-pass stop + I4 shadow
check. Worker Codex sol high on task docs/m2/tasks/sealed_loop_stall.md (branch wip/sealed-loop-stall) -> Opus full review -> rehearsal A'
(--max-passes 3, scratch) + rehearsal B again -> then the command below becomes valid (unchanged; default --max-passes 40).

(superseded) **21 Dec 05:05 (Opus, night work): ARJUN'S NEXT STEP.** Sealed driver (scripts/dataset_v0_sealed.py, merged f264747) rehearsed on scratch
copies with fake held folders: rehearsal B ran S0-S7 with I1-I7 PASS and a clean allowlisted stdout; rehearsal A showed the multi-pass topup loop
(results: docs/m2/step6/candidates_v0_result.md). **Before running: stop rehearsal A** if still alive (`kill 215240`; scratch only), and make
sure nothing else heavy runs. Then, in /home/arjun/polyzero-m2 (takes ~1 h to several h; prints counts only):
`CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 OMP_NUM_THREADS=1 setsid nohup /home/arjun/polyzero/.venv/bin/python scripts/dataset_v0_sealed.py --pinned /home/arjun/polyzero-dsrun --public out/dataset_v0 --seen-drops out/contam_v0 --state docs/m2/step6/pre_held_state.json --folders targets/h1 targets/h2 --sealed-dir out/sealed/dataset_v0 --release out/dataset_v0/final --contam-workers 14 --topup-workers 8 > out/ops/sealed_run.log 2>&1 < /dev/null &`
Do NOT touch out/dataset_v0, out/contam_v0/seen_drop* or /home/arjun/polyzero-dsrun before it. After it: senior reads out/ops/sealed_run.log
(counts only), runs check_programs_manifest on out/dataset_v0/final, asks the advisor for the manifest-freeze FINAL. No training before that.
Note: real_step7 expects `<root>/dataset/` -> point it at out/dataset_v0/final/ (symlink) at that step.

(superseded) **20 Dec 23:10 (Opus, night work):** seen top-up loop CONVERGED (13 passes, 2,762 seen drops, 122,072 ok ids; short: cottage/medium/plain
126/185, crystal_cluster/small/varied 433/463). Advisor FINAL D60 (docs/m2/advice/20261220_2250_held_drops_leak.md): **ALL earlier held
commands in this file are SUPERSEDED and must NOT be run** (they would skip 777 ok rows). Held contamination + held top-ups + `final` run only
in `scripts/dataset_v0_sealed.py` (Arjun runs it once; command in the ruling). docs/m2/step6/pre_held_state.json committed. Next: Codex
worker writes the driver + tests (task docs/m2/tasks/dataset_v0_sealed.md) -> Opus reads it in full -> senior rehearsal on a scratch copy
with fake held folders -> hand Arjun the command. Agents never open out/sealed/.

(superseded) **20 Dec 21:40 (Opus, night work; Arjun: "work tonight").** Watcher ON. Running: topup PASS 1 with the seen drops only (pinned
worktree, PID + log in out/ops/senior_jobs.txt). Why safe: topup is repeatable and `final` keeps, per cell, the first quota non-dropped
rows in seed order, so pass 1 (seen drops) + pass 2 (after Arjun's held drops) selects the same programs as one pass with all drops.
**After it: copy out/dataset_v0/topup_programs.jsonl -> out/contam_v0/topup1_programs.jsonl** (pass 2 overwrites it), seen
contamination on it (senior). Morning, Arjun: held run on programs_ok.jsonl (17:50 block) AND on topup1_programs.jsonl
(same command with `--programs out/contam_v0/topup1_programs.jsonl --drop out/contam_v0/held_drop_topup1.jsonl --sealed out/contam_v0/held_sealed_topup1.json`).

(superseded) **20 Dec 21:35 (Opus) — STOPPED for the day (Arjun on Windows). NOTHING IS RUNNING. Watcher paused** (scheduled task f8d69387).
Next session: Arjun's held run (17:50 block command) -> topup (20:45 block) -> seen + held contamination on topup_programs.jsonl -> final.

(superseded) **20 Dec 20:45 (Opus):** seen contamination DONE (1,926 drops; docs/m2/step6/candidates_v0_result.md). Pinned worktree checked:
_verify_code_shas passes vs candidates_meta; native lib built there, sha 0883c33f... = the build's. **Waiting for Arjun's held run**
(command in the 17:50 block; safe now). **Topup command (after held_drop.jsonl exists), from /home/arjun/polyzero-dsrun:**
`CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 OMP_NUM_THREADS=1 nohup /home/arjun/polyzero/.venv/bin/python scripts/build_dataset_v0.py topup --out /home/arjun/polyzero-m2/out/dataset_v0 --judge-raster native --workers 8 --drop /home/arjun/polyzero-m2/out/contam_v0/seen_drop.jsonl --drop /home/arjun/polyzero-m2/out/contam_v0/held_drop.jsonl`
(check `--help` first.) By design topup writes topup_programs.jsonl: run seen (senior) + held (Arjun, 2nd short run) contamination on
it with new drop files, then `final` with all four drop files. Then `final` (FINAL ruling before the manifest freeze).

(superseded) **20 Dec 19:30 (Opus) — STOPPED for the day (Arjun uses the PC from 19:00). NOTHING IS RUNNING.**
The seen contamination run was stopped by the senior at 1 h 47 min: the parent held 21.8 GB (RAM nearly full), no output.
Cause + fix: docs/m2/tasks/contam_memory.md (keep only packed silhouettes; exact). (20:30: fix MERGED c54299e; seen run DONE, 1,926 drops, out/contam_v0/seen_drop.jsonl; the held command is safe now.) Next: delegate contam_memory (Codex sol medium) -> review/merge -> seen run
(--workers 14) -> Arjun's held run -> seen_drop.jsonl -> topup/final in the pinned worktree. Watcher paused.

(superseded) **20 Dec 17:50 (Opus):** candidates DONE (62,159 s) and **D59 codec check PASS** (docs/m2/step6/candidates_v0_result.md).
Merged + pushed: wip/dataset-resume, wip/contam-workers. Pinned worktree for topup/final: /home/arjun/polyzero-dsrun (wip/dataset-v0-run).
Running: `gen_contamination.py --refs seen --programs out/contam_v0/programs_ok.jsonl --workers 14 --out out/contam_v0/seen.json`
(PID in out/ops/senior_jobs.txt). After it: seen drop JSONL = rows with drop != null -> out/contam_v0/seen_drop.jsonl.
**Arjun's held run (he runs it; prints family counts only; ~30-40 min; start after the seen run ends), in /home/arjun/polyzero-m2:**
`CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 OMP_NUM_THREADS=1 /home/arjun/polyzero/.venv/bin/python scripts/gen_contamination.py --refs held --folders targets/h1 targets/h2 --programs out/contam_v0/programs_ok.jsonl --workers 14 --drop out/contam_v0/held_drop.jsonl --sealed out/contam_v0/held_sealed.json`
Then (pinned worktree, out symlink/--out to /home/arjun/polyzero-m2/out/dataset_v0): `topup --drop seen_drop.jsonl --drop held_drop.jsonl` -> `final` (FINAL ruling before the manifest freeze).

(superseded) **20 Dec 05:15 (Opus, night work):** merged + pushed: role_no_split 3db01ad (D59: role = argmax in topk_tokens, no role log-prob in
ranking, R6 NLL excludes role; ruling: D58 val-A checkpoint selection / dtype parity keep full NLL as registered) and beam_test_fix 7e610ee
(stale fixture: angle class 0 is 20 deg since D59). dataset_v0 + report_speed tests 269/269 PASS on 6fed2ef.
**Running:** dataset candidates PID 46112 (cell ~50/303 at 05:00, ~20-25 cells/h -> done ~noon; then the D59 codec count check).
**Test sweep after D59 (stopped at 05:10, load 56 on 32 threads):** 34 files PASS. Load-sensitive, to rerun ALONE after the build:
test_discrete (4 fail: time-budgeted search out_of_time under load) and the 7 test_gen_{buildings,medieval,nature}_{a,b}, scifi_a
(hit the 40 min cap); plus every file not yet run (list: files.txt minus SUMMARY.txt in the senior scratchpad, or rerun all).
**Test sweep DONE 10:05 (7e610ee): every test file PASS** (101 files; test_discrete 9/9 when not overloaded; the slow gen files
need ~40-80 min each, run with a 7000 s cap; test_h1/h2 not run). Dataset candidates: cell 135/303 at 09:37, done ~18:00.
**dataset_resume reviewed, committed on branch wip/dataset-resume (NOT merged): merge into wip/m2 only after the running
candidates build ends** (merging earlier changes build_dataset_v0.py under a live run; its code sha record is read at the end).
Arjun waits for the build (~18:00) before shifting to Windows. Later restarts: `candidates --resume ...same args...`.
**Plan to 19:00 (Arjun stops the PC at 19:00, 20 Dec):** build ends ~17:00 -> D59 codec count check -> merge wip/dataset-resume
and contam_workers (Codex sol, docs/m2/tasks/contam_workers.md) -> `--refs seen` contamination with --workers 14 (~30 min; pilot
0.2 s/program serial) -> Arjun's held run, his command written here, ~30-40 min with --workers. **Provenance:** both merges change
files in _code_shas (build_dataset_v0.py, gen_contamination.py), so topup / final must run from a worktree PINNED to the build's
code (git worktree at f4874a1 = same code files as 6fed2ef, branch wip/dataset-v0-run, never edited); _verify_code_shas then passes.
**Never put tests/test_h1.py / test_h2.py in an agent sweep** (they were started by mistake, killed, logs deleted unread).

(superseded) **20 Dec 00:25 (Opus, night work):** codec FROZEN (D59, 6fed2ef: W256, 10 angle classes, 47 roles + other; codec_freeze merged).
Running: `build_dataset_v0.py candidates --judge-raster native --judge-hidden native --workers 8` (out/dataset_v0, ~10-11 h; PID in
out/ops/senior_jobs.txt) and tests/test_dataset_v0.py + test_report_speed.py. D59 rule: codec:{encode,decode,table,legality,build,gate}
must total 0 in candidates, else stop before topup. Next: check the codec counts -> topup/rest of the stages -> `--refs seen` contamination
-> Arjun's held contamination run (command written here when ready) -> final + manifest freeze -> real_step7.

(superseded) **20 Dec 00:15 (Opus, night work, Arjun asleep):** D54 run 3 PASS (exact 3082/3082) -> W256 (advisor FINAL, docs/m2/advice/20261220_0005_codec_freeze_roles.md).
Running: Codex sol HIGH on docs/m2/tasks/codec_freeze.md (angle table blocker, roles option B, dataset codec checks, freeze shas, table run).
Next: review + merge it -> senior writes the D59 freeze row (pre-registers codec:* = 0) -> `build_dataset_v0.py candidates --judge-raster native
--judge-hidden native` on the whole PC -> `--refs seen` contamination -> morning: Arjun's held run (command in this block when ready).

(superseded) **19 Dec 19:10 (Opus): STOPPED by Arjun (power cuts). NOTHING IS RUNNING.** codec_exact_fix MERGED 3e04d02 (advisor FINAL;
6 market_stall programs now exact, other 3,076 encodings unchanged; 250 tests). import_smoke MERGED (59/59 PASS). p48 regression PASS (333.9/s).
D54 bake-off run 2 died in a power cut at 802/3082 (out/bakeoff/run2), run 2b stopped by Arjun at the start (out/bakeoff/run2b): both
partial, never used. **Next command when Arjun says start** (fresh folder, ~5 h, 14 workers; kinds = the 52 in out/bakeoff/run1/rows.jsonl):
`codec_bakeoff.py --kinds <52 kinds> --seeds 10 --variants W256,P256,W128,P128 --modes exact,bins,jitter,size --size-lo 0.0009 --workers 14 --out out/bakeoff/run3`
then D54 rule → codec freeze → dataset candidates. Watcher paused (scheduled task f8d69387; re-enable on start).

**19 Dec 16:40 (Opus): work restarted, PC fully ours (Arjun).** Gemini both accounts at 100 % week (acc 1 back 19 Dec 23:33,
acc 2 23 Dec): Codex sol (low/medium) does the work, astra only for hard bugs, xhigh only after high failed; free OpenCode models
for small clear jobs; Opus reviews. Watcher moved to opencode deepseek-v4.1-flash-free. Running: p48 regression (alone, timing),
Codex sol on docs/m2/tasks/codec_exact_fix.md. Then: new full bake-off → D54 rule → codec freeze → dataset candidates.
**git push fails since the reboot (GitHub token gone): commits are local until Arjun signs in again.** Plan after M2: docs/POST_M2_ROADMAP.md.

**D54 BAKE-OFF RUN 1 (ended 16 Dec 20:31, 3,082 programs, 0 errors): FREEZE BLOCKED by rule (1).** Exact gate 3076/3082 for every variant.
The 6 misses are all market_stall (small + medium: plain seed 3, varied seed 5, hard seed 5): max|dv| 1.17e-4 and 1.04e-4 m against 1e-4;
faces, seams and full gates are equal. The limit stays (R1): find the rounding cause, fix it, then a NEW full run (~5 h, 14 workers).
What rules (2) and (3) would say on run 1 (not a decision): size 256 (W128 size-only mean IoU .98369 < .99); frame W (jitter mean IoU
P256 .69196 < W256 .77097 - .01; bins-only .90399 < .93791 - .005). Numbers: docs/m2/step6/codec_bakeoff_run1.json, rows in out/bakeoff/run1.
Look at too: with a half-step jitter only 13-18 % pass the full gates, so the policy needs good residuals or the refine stage.
**NOTHING IS RUNNING. Waiting for Arjun's new task; next in line here: the market_stall rounding fix.**

**STOP after the codec bake-off (Arjun, 16 Dec 18:15; replaces "never stop"):** when out/bakeoff/run1 ends, record its result, push,
start nothing new (no dataset build) and wait: Arjun has another task to discuss first.
raster_judge_equiv on all 52 kinds PASS (19:04): 1,567 programs, 0 different (docs/m2/step6/raster_equiv_52.json). 

**State 16 Dec 15:40 IST.** Limits: scripts/ops/quota.sh. Senior's shell jobs: out/ops/senior_jobs.txt. Plan by hardware first (DELEGATION: about 16 report processes).
Wave 1 merged (16 kinds, reference hashes docs/m2/step6/kind_hashes_wave1.json); rehearse_step7, all step-7 fixes, the `usable` guard merged.

**Generator sets** (each: gen_dead_params.py scan, gen_writer_audit.py, look at the sheets, 200-seed reports, full tests with Blender, Codex terra medium review,
gen_writer_merge.py --check then merge, kind hash compare, dependent tests, push; delete docs/TASK.md, docs/WRITER_PROMPT.md, .pytest_cache in DEST first):
- scifi-A MERGED 3df318c; nature-B MERGED (registry 28 kinds; nature family complete, coverage too). Reference hashes: docs/m2/step6/kind_hashes_wave2.json.
  Steps for the next set: fast_reports.sh, gen_writer_merge.py, scripts/ops/set_merge_checks.sh SLUG KIND..., report --merge into docs/m2/step6/gen_SLUG, commit, push.
- medieval-B MERGED 48e0706 (34 kinds). Family `inset` comes from the pilot kind treasure_chest.
- scifi-B 4fa5287, buildings-A + -B b4e00e9 MERGED: **all generator sets are in, 52 kinds** (48 train + 4 held-out); all reports PASS, coverage complete. Reference hashes: kind_hashes_wave3.json
  (being recorded 15:30; commit it when scratch wave3.log ends).

**NOW (15:40): the order of docs/m2/step7_registration.md point 14.**
1. Codec bake-off D54 runs: out/bakeoff/run1 (PID in out/ops/senior_jobs.txt, 14 workers, ends about 19:00); size_lo 0.0009 from out/bakeoff/field_stats.json (3,082 programs, parts_max 32).
   Then Opus applies the D54 rule, writes default.yaml model.actions_v1 + actions_v1_fields.yaml + sha row, commits: codec freeze.
2. raster_judge_equiv full run; p48 regression alone at load < 1; then `build_dataset_v0.py candidates` (native raster + hidden, 8+ workers, about half a day) → `--refs seen` → Arjun's held run → `final`.
3. real_step7 + check_manifest MERGED 9469254 (reviewed). Run every stage from ONE separate worktree that gets no commits while a
   training stage is unfinished (the resume checks HEAD); the plan sha line is committed between `plan` and `policy_full`.
4. Dead-parameter scan of all 52 kinds done (16 Dec 17:10): no generator change needed. Only dead_tree `twigs` (too thin to ever be
   built) and pine_tree `orn_count` (the detail level decides) do nothing; left as they are, since removing them shifts the random
   draws and would cost new reports for no new variety. The other hits are conditional or already used inside _params().
Gemini 1 is at 96 % of its week: no new work there before 19 Dec 23:33; the watcher runs on Gemini 2 (back 16:31).

**Merged 16 Dec afternoon:** data_speed 5916d84 (D57; labels identical on 28 kinds; 245 tests), near_copy_table 51fa559. **D58** = docs/m2/step7_registration.md: all rules of the real step-7 runs;
its point 14 is the order of work after the last set.

**Fast reports are MERGED** (c433319, D56): 3.3x faster, same bytes (167 tests). Run them with `scripts/ops/fast_reports.sh DEST SLUG KIND...` (nohup). After a change in native/src:
`cd native && ~/.cargo/bin/cargo build --release --offline`.

**Practice run of step 7 is CLEAN** (16 Dec 11:24, GPU, 300 programs of 2 kinds, weights deleted, never a result; /home/arjun/pz-rehearsal/out/rehearsal/gpu1/summary.md): every stage exit 0,
canaries 0 misses, identity 0 differences. It shows that candidates and value labels are the slow steps. Both are faster now (D57). Real cost: about 3 CPU-s per candidate.
Still needed before a real step-7 run: the steps of docs/m2/step7_registration.md point 14.

## RESUME HERE (15 Dec ~19:45, Claude Opus 5.5) (superseded; details still valid)
Start prompt (any model, any tool in T3 Code, folder /home/arjun/polyzero-m2):
> Read AGENTS.md completely and follow it. Then read the top "RESUME HERE" block of docs/HANDOFF.md and
> docs/MODEL_ROTATION.md, find your role, and continue the next task from HANDOFF that your role is allowed to do.
> Before you stop or run out of usage: commit, and rewrite the RESUME HERE block.

Multi-model from now on: read AGENTS.md and docs/MODEL_ROTATION.md first (tiers; queue decisions in
docs/m2/ADVISOR_QUEUE.md). Nothing is running; the PC is idle.

**Delegation (20:30):** docs/DELEGATION.md. Merged: r6_gate (Sol, reviewed ACCEPT). Running or waiting for review:
`shakedown`: PARTIAL (Sol wrote scripts/shakedown_step7.py, stopped 20:45 before test + smoke; Hydrogen headless
failed 3x). Worktree /home/arjun/pz-task-shakedown, branch wip/task/shakedown. Next: a Hydrogen T3 thread in that folder
finishes it (prompt in DELEGATION.md "T3 thread"); then the senior reviews `git diff wip/m2...wip/task/shakedown`,
merges, and writes the 9(v) beam decoder spec for astra or sonnet-high. From now on work runs from T3 Code.

**Done since 15:40 (all committed, tests pass):** decode_v1 (greedy, legality masks incl. the tier copies rule,
kernel/IR errors counted), eval_step7.py (Fast IoU on the 7 / val_a512), canary_check.py + trainer canaries,
value labels in the table codec + value_data/value precompute/train_value_step7 (LeafHead on the frozen trunk),
provenance.py (R11: every checkpoint/eval row; real runs refuse a dirty tree), scripts/stop_d.py (STOP D, one look,
pre-registered; smoke runs end to end), BrainV1.topk_tokens (greedy = K 1) and BuildCache plumbing in prefix_inputs.

**Wave-1 writers (Claude-only track) were cut by the usage limit again (~17:40).** Backups + transcripts:
docs/m2/step6/writer_wip/*-2.tar.gz, transcript_*_2.jsonl.gz. State:
- medieval-A `/home/arjun/gen-writer-medieval-a`: 6 kinds + tests/test_gen_medieval_a.py; the full gen.report ran in 3
  parts (out/gen_medieval_a/dev/part_1..3, report_part_1/2.txt exist); part 3 + the merged report not finished.
- nature-A `/home/arjun/gen-writer-nature-a`: all 6 kinds + tests/test_gen_nature_a.py; per-kind report parts in
  out/gen_nature_a/parts: rock_arch and dead_tree passed; palm_tree, broadleaf_tree (and bush, rock_cluster: check)
  not finished.
- Next (Claude): one fresh writer subagent per dir with docs/m2/step6/prompts/prompt_<slug>_cont.md + "finish the
  report parts that are missing, then the full report"; then audit (gen_writer_audit.py with the NEW transcript) →
  review → gen_writer_merge.py FAMILY A DEST --base 591cd80 → wave 2.

**Step-7 tasks a tier-B model can do now (in order):**
1. 9(v) beam decoder: `decode_v1.beam(model, tgt, cfg, B=8, K=16)` = arm A: each beam keeps (tokens, cache, logp);
   expand with BrainV1.topk_tokens(K) on prefix_inputs(..., bc=BuildCache(cfg, native="scalar")); score children by
   logp (value head optional, flag); keep the best B; finished beams scored by the exact verifier (judge, as in
   eval_step7.decode_score). Tests: B=1,K=1 equals greedy token-for-token on the 7; native="scalar" vs None give
   byte-identical tokens and meshes on the 7 (D44(11) identity, docs/m2/stop_c/advisor_stopc2_review.md item 3).
2. R6 regression gate script: compare a candidate checkpoint vs the incumbent on the 7, val_a512 Fast IoU, val-A NLL;
   fail on > 1 % NLL or > .005 IoU worse.
3. Shakedown script: samples/s CPU-4 per preset, bf16 vs fp32 loss parity on 64 samples.
Then queue a pre-registration row for the real step-7 runs (ADVISOR_QUEUE; Opus rules on it).

**Waits for a free CPU, one at a time (tier B/C may run exactly as written):** scripts/ops/p48_regression.sh
(nano15 < 328 → queue), raster_judge_equiv full run. **Opus only:** codec_field_stats → size_lo → codec_bakeoff → D54
→ freeze; dataset waves 2–4 → contamination → Arjun's held contamination → final + manifest freeze → real step-7 runs
→ STOP D.

Older blocks: docs/HANDOFF_ARCHIVE.md (history only, not needed to continue).

## Where we started (9 Dec 2026)
Arjun asked for a small self-evolving AI that builds 3D objects in Blender: low-poly meshes only, flat colours, editable output, better than Claude in this one niche, open source, trainable on his own PC. Design went through 4 critique rounds.

## Where we are now (11 Dec 2026, night, native Linux)
- **M1.7 D11 kill gate: PASS (advisor PASS), at the boundary.** One blind attempt on all 45 (GPU, 1.6 h).
  - Tiers 1+2: reach **26/32** (need 26), identified **31/32** (need 29), 0 gate/export failures, max 271 s/prop.
  - 38_grindstone passed by 3e-5 (≈ 1 pixel).
  - The 27 props never seen in smoke reach 21/27 = 77.8% (< 80%, not gated).
  - Contact sheets: shapes right, structure often wrong (tilted thin parts lost, open frames filled, small colour parts lost, ~1.5–2× parts). D39 (f)–(h).
  - Evidence: `docs/m1_gate/`.
  - Merged to local `main`, tag `m1.7`.
- **M0, pre-M1, M1.1–M1.6 done** (advisor PASS each). **M1.6 = blind build from renders** (D38): carve the target hull from 512 px renders → best-first slab decomposition → compaction (arrays/mirrors) → eval-budgeted refine → prune → residual additions → final refine + stage E. Gate 63/63 ≥ T (7 examples × seeds 0–2 × GPU / CPU-16 / CPU-4), step-8 advisor PASS on 1619335 (D38 lists 4 deviations as built). Regression: refine bench 21/21, `--discrete` 14/15. **451 tests pass (~6 min).**
- **Low-end PC (D29, D37):** CPU-4 runs give the same results as the GPU run for run (eval budgets, not the clock, end the search), except 43_burger in the M1.7 check (refine clock backstop, D39 f; fix = D40(1)). Windows 11 CPU-only run (WINDOWS_REPORT.md) matched Linux; its two test problems are fixed (`.gitattributes` LF, `needs_blender` skip guard, `blender.exe`).
- Files: builder `search/add.py` (+ `carve.py`, `decompose.py`, `compact.py`, `palette.py`), refine `search/refine.py` (+ `discrete.py`, `contact.py`, `chamfer.py`), Judge `judge/soft.py`, `judge/blind.py`. Benches: `python -m polyzero.bench.build_examples [--seeds 0 1 2] [--threads 4]`, `python -m polyzero.bench.refine_examples [--discrete]`.
- **Planned, not built (D32):** multi-view user input (1/2/4/6 views), after M1.8 (D40). **Later ideas (Arjun, 11 Dec, after M3, not now):** a family of narrow models (mesh → texture → animation → coding, e.g. a Godot-first game-code model) and an app to publish niche models; Arjun has ~3–5 months (last semester).
- **Git:** `main` (local) = M1.7 merge + tags `m1.6`, `m1.7-gate`, `m1.7`; GitHub `main` is still d4cfab7 (nothing pushed). Post-gate work on `wip/m1.8` (local). To push: in Claude's app run `cd /home/arjun/polyzero && PUSH_BRANCH=main ./scripts/push_to_github.sh` (Run button), or double-click "Push PolyZero to GitHub" on the Desktop; tags: `git push origin m1.6 m1.7-gate m1.7` after.
- **Windows side (D33):** native Windows works for CPU runs (WINDOWS_RUN.md); WSL2 needs SVM in the BIOS. Use native Linux for real runs.

## Where we left off — exact next step
Plan D40 (advisor, M1.7 gate review). Branch `wip/m1.8` from `main`. In order:
1. ~~Burger clock fix~~ **DONE** (7c80ae5): `s_per_eval_cpu4` 0.17; re-check passed (CPU-4 burger 3500 evals .939, no CLOCK; GPU byte-identical; pytest 453).
   - Also done: H1 tooling (`bench.target_features`, `bench.heldout`), `m1_gate --set h1`, M1.8 step 0 metrics (cIoU, part ratio; 45 baseline in `docs/m1_gate/gpu_s0_step0_metrics.json`).
2. **Held-out set H1** (D40(2)):
   - The advisor approved the quotas and list with changes (D40 i–ix).
   - **A fresh subagent is writing it now; Claude must not open H1 files, previews or baseline sheets until the M1.8 verdict.**
   - Write 32 props (12 tier 1 + 20 tier 2) in `targets/h1/`.
   - Hard gates on the true programs, distinctness on the 77-prop gallery, sha256 manifest, freeze.
   - Never used for development.
3. **H1 baseline** with the frozen `m1.7-gate` code (`git worktree` at the tag), GPU seed 0, report only (~1.5 h).
4. **M1.8 "builder structure"** (D40(4)), time-boxed to 2 sessions:
   - Plan, then advisor review, then code.
   - Report-only metrics first.
   - Then rotated prims → colour-aware decomposition → part economy → open frames.
   - Bar pre-registered before code.
5. **STOP before M2.** It needs Arjun: approve D34 (`docs/ARCHITECTURE_V2.md`) and pick the 3 generator categories. D32 multi-view is optional after M1.8 (logic + rendered-view bench only).
6. **Work modes (D33):** PC when Arjun is here; Colab (`notebooks/colab_polyzero.ipynb`) for heavy runs; a Claude Code cloud session when the PC is off; GitHub is the hand-off.

## Queue for Arjun (needs him, not Claude)
- **New 11 Dec night, read first:** D11 passed **at the boundary**.
  - Grindstone passed by +3e-5; the 27 unseen props reach 21/27 = 77.8%.
  - Look at the 3 contact sheets: `docs/m1_gate/gpu_s0_sheet_tier1.png`, `…tier2.png`, `…tier3.png` (columns: target game view, target front, rebuild game view, rebuild front).
  - Then review D40, the post-gate plan: fix builder structure on a fresh held-out set before M2.
- **Needed before M2 (Claude stops there):** approve or change D34 / `docs/ARCHITECTURE_V2.md`, and pick the 3 generator categories for M2 (e.g. the props your game needs first).
- Push `main` + tags `m1.6 m1.7-gate m1.7` when you want them on GitHub.
- 11 Dec: review D39 (Claude/advisor decided the economy leak: tier-based economy for blind builds, one-line undo).
0. Delete the `polyzero-push` GitHub token if not done (github.com/settings/personal-access-tokens).
1. Look at `docs/previews/*.png` and `out/targets2/*.png` (45 targets); open `.blend` files in Blender when you can.
2. Run `./scripts/push_to_github.sh` whenever you want the latest commits on GitHub; delete the token afterwards (and any old ones pasted in chat).
2. Review D18, D20, D21 in DECISIONS.md.
3. Pick the git author name/email (change before pushing, or history must be rewritten later).
4. Log out and in once (render/video groups). GPU already works.
5. D12: run 10 of your prompts on Meshy and Tripo free tiers and save the results (M1 baseline).
8. Read `docs/ARCHITECTURE_V2.md` (D34) and approve or change it; it shapes M2 onward (M1 unchanged).
6. Review D31 (M1.5 as built; the bench start is easier than planned) and say whether discrete enumeration may move to M1.6.
7. Run `./scripts/push_to_github.sh` to push the M1.5 commit when you want it on GitHub.

## Last 10 decisions (full list in DECISIONS.md)
- D42 M1.8: outline + colour cuts on; A16 start rule (floating-only starts kept); guard vs M1.7; cap-lifted CPU = dev numbers only; prune bar; native pre-gate run before H1.
- D40 Post-gate plan (advisor): burger clock fix, held-out H1 (32 props, frozen), H1 baseline, M1.8 builder structure (rotated prims, colour-aware split, part economy, open frames) with a pre-registered bar; stop before M2.
- D39 M1.7 gate protocol (pre-registered) + **result: PASS at the boundary** (26/32, 31/32; deviations f–h).
- D38 M1.6 blind build (advisor PASS 11 Dec, 63/63; deviations recorded).
- D22 Kernel repairs (clamps too-wide widths, drops empty selections).
- D23 Self-intersection gate per part.
- D24 M1 plan; D25 renderer (orthographic, framed from the target).
- D26 45 game-asset targets, T = 0.85, D11 judged on the 32 tier 1+2 props. **Arjun to review** (Claude-written props).
- D27 Hidden-geometry gate (area-based, contact faces excused).
- D28 Judge v0 soft terms; final-result rule picks by IoU, not total.
- D29 Low-end-PC goal; `cma` via a thin wrapper.
- D30 Speed fix: pre-pose build cache; `analyse` kept; known `coincident_faces` grid case (≤ 0.5%).
- D34 (proposal) Architecture v2, `docs/ARCHITECTURE_V2.md`: durable core + swappable brain, characters as Track C after M3, Nano sized by measurement, Judge ≤ 10 ms on 4 cores before v0.1. **Arjun to review.**
- D37 CPU speed (render buckets up to 384, identical output) + budgeted D28 final rule (safe first, IoU prune, cap as safety net) + repair/rollback under the search cap (advisor PASS 11 Dec).
- D36 M1.5 stage E discrete enumeration (advisor PASS 11 Dec): score all neighbours → polish the gaining ones by gain → accept vs a control polish, IoU no drop. Known limit + trigger before M1.6.
- D35 Personal layer: region editing (select + remove/patch/add/replace), flaw catalogue (where big models fail), session log → local profile (then deleted), ~30–40 game style cards. Logging from M2, ships with v0.1.
- D31 M1.5 continuous refinement as built (schedule, gradient stage, repair/watch, per-part units, tier time caps, easier bench harness). **Arjun to review.**
- D32 (planned, not built) Multi-view input: user picks 1 / 2 / 4 / 6 views (front; +back; +left/right; +top/bottom). After the M1.7 gate, with image targets. Untextured, flat colours. Steps + milestone hooks in IMPLEMENTATION.md §8.1 — every later milestone (M2, M3, M5, M6) must include its multi-view item. (D31 is reserved for the M1.5 refine decisions.)

## Known issues
- Kernel limits: bevel fails on corners with 2+ unselected edges; self-intersection inside a part only guarded for recesses (`pierce`).
- Not in M0: colliders, LODs, FBX export.
- ROCm on RDNA4: GPU works; log out/in still pending. Claude desktop on Linux is beta. Weekly limit is tight: one milestone step per session.

## Standing rules (Arjun's)
- Simple, actionable solutions. Plans in **Task List → Implementation Plan → Verification**.
- Read existing files first; minimal diffs. ALL tunable numbers in `polyzero/configs/default.yaml`.
- Logic separate from visuals. Update DECISIONS.md, IMPLEMENTATION.md, HANDOFF.md every turn of real work.
- Context meter line `Context ~XXK / 300K used, ~YYK left` on every 3rd message and when asked "context?". Near 300K: finish the task, rewrite this file.
- Say plainly when something was not run.
- Datasets: only CC0 or CC-BY, licence recorded. Never force-push. Never type or use credentials/tokens; Arjun does the login himself. No sudo without asking with the exact command. Don't activate cloud credits until Arjun says so.
- Working model: Sonnet builds; Opus `advisor` reviews plans, helps after 2–3 failures, gates milestones (no milestone is done without PASS).

## Read order
`HANDOFF.md → DECISIONS.md → IMPLEMENTATION.md → only the code files for the next step`
