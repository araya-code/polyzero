# PolyZero — HANDOFF

**Project:** PolyZero — an open-source, AlphaZero-style AI that builds clean, flat-coloured low-poly 3D models in Blender from a text prompt or image, and improves itself by search + self-play. Owner: Arjun (Sharv Studio). Licence: Apache-2.0.
**North star (Arjun + Claude's shared plan, Claude's design):** the best untextured, flat-coloured low-poly 3D model maker — better than Claude and every market tool (Meshy, Tripo, …) in this one niche, hard to beat there — running locally on any PC (D29). Judge every change by: does it make the low-poly output better, or keep it running on any PC?
**Design doc (source of truth):** https://claude.ai/artifact/ENcKRehCa5bUKSQ8quniTt (key parts copied into IMPLEMENTATION.md).

## RESUME HERE (13 Dec ~18:30, native Linux) — START HERE
- **Pre-gate attempt 1 (tag m1.8-gate) STOPPED by the D42(7) trigger:** burger 450.6 s > 450 (dish 339, candelabra 319; all byte-identical to the reference). `m1.8-gate` retired, kept. Record: `docs/m1_8/pregate1_trigger/`, D44(10).
- **Fix (Arjun's fallback, advisor APPROVED):** covered-pixels rasterise, byte-identical (3556/3556 calls, tests vs frozen `tests/raster_old.py`), rasterise 230 -> 110 s. Evidence `docs/m1_8/raster_fix/`.
- **Next, in order (D44(10)):** (1) commit C1 = fix + tests + pregate defaults (m1.8-gate-2, out/m18_pregate2), full pytest; (2) 66-row reference rebuild on C1 into `out/linux16_ref2` (idle); (3) compare vs `m1.8-gate:docs/m1_8/ref_cpu16` (progs SHA lines, iou/evals/parts/failures/budget, cross_os, bar D42(6) section) — any diff: STOP, Arjun + advisor; max lifted t1+2 wall > 400 s: STOP, advisor; (4) `ref_build` in place into docs/m1_8/ref_cpu16 with --commit C1 --cross docs/m1_8/d43_ref_partial, commit C2, tag `m1.8-gate-2`, Arjun pushes; (5) pre-gate from gate45 (out/m18_pregate2); (6) checkpoint B; (7) H1 gate; (8) checkpoint C.

## RESUME HERE (13 Dec ~16:30, native Linux) (superseded)
- **Reference done (D44):** `docs/m1_8/ref_cpu16` (66 rows, Linux CPU-16, 00ff733, idle; `ref_build --cross` REFERENCE OK, exit 0). D42(6) bar OK on it (floors 21/21, t1+2 reach 30, ID 32/32, mean .9268). Run evidence `docs/m1_8/ref_cpu16_run/` (logs, load, pip freeze).
- **D44(8) (advisor + Arjun "Accept"):** 3(b1) is a portability check (41/53 identical; 12 m1v2 mismatches, no reach/ID/floor change, |d| <= .0126..016, mean +.0003); Linux reference = the only gate reference. Checker: `pregate_common.xo_problems`; ref_build/pregate_check updated; tests.
- **450 s trigger:** burger 444.9 s lifted. `pregate.py gate45` builds the 3 slowest t1+2 first and stops if > 450 s. **Arjun's fallback: behaviour-identical speed fix + full 66-row rebuild, byte for byte.**
- **CPU-4 union timing done** (`docs/m1_8/cpu4_union/`, 11 props, 10/11 byte-identical to CPU-16; bed .8422 vs .839 = thread variance). **Cap proposal (D40(1), max(current, ceil5(2 x max))):** `refine.enum.max_seconds.tiny` 30 -> 70 (dish CPU-4 33.5 s), `refine.final_max_seconds.tiny` 15 -> 65 (burger CPU-4 32.27 s), `refine.final_max_seconds.medium` 30 -> 40 (watchtower s1 CPU-4 18.61 s); others unchanged.
- **Guard hook:** `.claude/hooks/no_pgrep_wait.py` + `.claude/settings.json` deny `pgrep -f` wait loops (the 3 h idle of 13 Dec); tests `tests/test_hook_no_pgrep_wait.py`.
- **Advisor checkpoint (caps + tooling): APPROVE WITH CHANGES, all done (D44(9)):** caps enum tiny 70, final tiny 65, final medium 40, and `build.s_per_eval_cpu4` 0.17 -> 0.33 (CPU-4 burger refine 0.320 s/eval vs clock 0.34); `cap_changes` allows only raised cap keys + s_per_eval_cpu4 vs the reference commit; gate45 stops on a missing first-three row.
- **Next, in order:** (1)-(2) done; (3) tag `m1.8-gate` on a clean tree after full pytest (see the tag commit), Arjun pushes branch + tag; (3b) before the window: `pregate.py --steps check` on the tag: the line 'reference commit vs tag ... only cap keys raised' must pass (gate outputs missing is expected); (4) in an idle Linux window (~4-5 h): `pregate.py --idle "yes: <Arjun>" --steps gate45 examples_gate rebuild3` then `--steps examples_cpu4 cpu4_slow6 check`; (5) advisor checkpoint B; (6) H1 gate (D43(6), isolation); (7) checkpoint C.
- **Arjun:** push with `git push origin wip/m1.8` (and the tag later).

## RESUME HERE (13 Dec ~12:00, native Linux) (superseded)
- **D44 (advisor APPROVE WITH CHANGES): the gate is back on native Linux CPU-16**, GPU hidden, project venv (py 3.14.4, torch 2.14.1+rocm7.2). Tooling for Linux committed (00ff733): `pregate.py` (no WSL steps), `pregate_check.py` (native Linux + reference torch, 3(b1) = ref meta.cross_os, (T) vs the reference), `ref_build.py --cross/--note`.
- **Byte check:** kite + burger = Windows byte for byte; **the dish differs** (Linux .8882/3764 vs Windows .8894/3944, split in stage E of the final phase). Deterministic, and the same on Linux for torch 2.14.1/2.15.0, Python 3.14/3.11, numpy 2.5.5/2.4.6, 16/4 threads -> OS maths runtime (glibc vs MSVC). Evidence `docs/m1_8/d44_diag/README.md`.
- **Running (started 11:57, ~5-6 h, idle, Arjun: "Yes, PC is free" 08:17):** the 66-row reference, `out/linux16_ref/run.sh` (45 s0 -> `out/linux16_ref/m1v2`, then the 7 s0-2 -> `out/linux16_ref/examples`; logs `out/linux16_ref/{m1v2,examples}.log`, load `uptime.log`, `status.txt` gets ALLDONE). Resumable: rerun `out/linux16_ref/run.sh` (done rows skipped).
- **When ALLDONE:** `python scripts/ref_build.py --m1v2 out/linux16_ref/m1v2 --examples out/linux16_ref/examples --commit 00ff733 --builder scripts/lifted_build.py --idle "yes: Arjun 13 Dec 08:17 'Yes, PC is free'; load in out/linux16_ref/uptime.log" --cross docs/m1_8/d43_ref_partial` -> it will exit 1 on the expected cross-OS mismatches; take the cross_os list + bar.txt to the **advisor** (D44(2): no tag before the ruling). Then D44(7): 450 s pre-check, CPU-4 union timing, caps -> advisor, config + reference commit, pytest, tag, pre-gate.
- **Lesson (13 Dec):** a wait loop `until ! pgrep -f NAME` matched its own command and hung 3 h. Wait by PID; 30-min heartbeat on long runs.
- **Arjun:** push with `git push origin wip/m1.8` (HTTPS needs a token).

## RESUME HERE (13 Dec ~08:00: Arjun moved to native Linux) (superseded)
- **State:** branch `wip/m1.8-prune` (pushed). Amendment-2 tooling APPROVED by the advisor (see the D43 bullets below). The Windows CPU-16 clocks-lifted reference run was **stopped** at 45/45 m1v2 s0 + 8/21 examples (s0 of all 7 + barrel s1); everything is in `docs/m1_8/d43_ref_partial/` (rows, programs, logs, `enum_time.py` = the builder that ran, sha256 a1f67672..., `idle_notes.txt`). Built at commit d6c33ca (polyzero/ tree 1623945c = current HEAD's).
- **Overnight timings are NOT idle** (D43(4)): Unity Editor used ~3.4 cores unattended all night (found 07:46, closed 07:47). The programs are valid (load does not change results); timings are not cap evidence. Not-idle walls (Windows CPU-16, lifted): t1+2 burger 699 s, dish 621, candelabra 586, bed 482, helmet 480 (450 s trigger); stage E tiny max 53.8 s (dish; cap 30), final() tiny max 18.6 s (burger; cap 15).
- **On native Linux, first ask the advisor for a re-plan:** amendment 2 says results depend on the thread count, not the OS (Windows = WSL at the same threads, kite/dish evidence), so native Linux CPU-16 should reproduce these programs byte for byte - check that first on a few props (e.g. kite, dish, burger) with `scripts/lifted_build.py --threads 16` vs `docs/m1_8/d43_ref_partial/m1v2/progs`. If exact, the gate machine can return to native Linux (D43 was only because Linux was unavailable); the advisor decides gate device (Linux CPU-16 vs the M1.7 GPU path), then: finish the 13 missing example rows, `ref_build` -> `docs/m1_8/ref_cpu16` (--builder the lifted builder, --idle note), idle re-time of the 13 cap props (list in `retime_idle.cmd`), CPU-4 union, caps -> advisor, config commit + tag `m1.8-gate`, pre-gate, checkpoint B, H1 gate, checkpoint C. If t1+2 wall > 450 s on the gate device -> Arjun decides.
- Rules unchanged: never open targets/h1/*, out/h1*, H1 contact sheets before the verdict; advisor at every gate; wip/* only; push after each piece.

## Previous resume (13 Dec: Windows-only plan, D43)
- **Arjun (13 Dec): no native Linux for now** (he uses the PC for game work). All work runs on this Windows PC: native Windows GPU (`C:\Users\Arjun\polyzero`, venv `.venv-rocm`, torch 2.15.0+rocm10.2.0) + WSL Ubuntu (`~/polyzero`, worktree `~/pz-next`). He approved the H1 gate on Windows GPU if the pre-gate passes there and the advisor approves the protocol: **D43 (advisor APPROVE WITH CHANGES)**. Memory note: m18-gate-on-windows.
- **Step 5 (builder-only prune, A17) done:** D42(6) bar met (dev numbers: 7 floors s0-2 21/21; the 45 reach 30 = 30, ID 32/32, no drop > .03, mean .9266, part ratio 1.658 -> 1.548; `docs/m1_8/prune_cpu4.jsonl`, `prune_bar.txt`). Advisor review changes made (tests, budget note in D42, prune fields in m1_gate rows).
- **D43 tooling (pre-freeze, bench/scripts only):** `m1_gate --lift-clocks` (needs `--names`; rows `clocks_lifted`), `machine()` records Windows CPU name, HIP, python, polyzero path, Blender version; `build_examples` prints the commit; `scripts/pregate.py` + `scripts/pregate_check.py`; `.gitignore` `/tools`. Blender 4.5.17 Windows at `C:\Users\Arjun\tools\blender-4.5.17-windows-x64\blender.exe` (sha256 checked; `setx POLYZERO_BLENDER` done).
- **Next, in order (D43 plan):** (0) full pytest in WSL green -> commit on `wip/m1.8-prune`, ff `wip/m1.8`, push -> **advisor checkpoint A** (diff under search/judge/kernel/render/ir = only the step-5 add.py change). (1) Arjun: High performance power plan, no sleep, Windows Update paused, Adrenalin overlay off (admin). (2) Windows clone: fetch + checkout, `git ls-files --eol | grep w/crlf` only .bat/.cmd, manifests ok (hash only), `pip install --no-deps -e .` into `.venv-rocm`, save `pip freeze`. (3) Windows pytest (`.venv-rocm`, POLYZERO_BLENDER). (4) Timing probe in an idle window: `build_examples --set m1v2 --names 43_burger 12_satellite_dish 34_candelabra --threads 16`; > 450 s or CLOCK -> speed work before the tag (programs byte-identical on the 7). (5) Tag `m1.8-gate`, push. (6) Pre-gate phase 1 on Windows GPU, idle: `.venv-rocm\Scripts\python scripts\pregate.py --idle yes --steps gpu45 examples_gpu rebuild3` (~4-5 h). (7) Phase 2 in WSL (`git worktree add ~/pz-gate m1.8-gate`; copy gpu_s0 rows/progs + logs + examples_gpu over): `--steps examples_cpu4` and `--steps cpu4_slow6` (2 parallel), copy back. (8) `pregate_check` -> **advisor checkpoint B**, evidence to `docs/m1_8/pregate_*`. (9) H1 gate on Windows GPU, idle: `m1_gate --set h1 --export --threads 16 --out out/h1_gate/gpu_s0`, then WSL CPU-4 slow-6 of H1 tier 1+2, D43(6) outcomes -> **advisor checkpoint C**. H1 isolation holds (per-prop log lines and the GATE line only).
- **13 Dec night, D43 amendment 1 (advisor):** timing probe on Windows GPU: burger = dev row; satellite dish CLOCK in stage E; **candelabra differs on Windows GPU** (.9304/14/4520 vs dev .9318/13/5027, also with clocks lifted) while **Windows CPU-4 and CPU-16 = the dev row** -> **gate device = Windows CPU, GPU hidden, 16 threads** (thread test on the dish: 8 t 487 s, 16 t 504 s, 32 t 601 s, all byte-identical; 8 is < 5 % faster so 16 kept). **Caps re-measured by D40(1):** stage E needs 40.3 s on the dish vs cap 30 s (tiny); final() only ~1.3 s. **Main measurement run started** (detached, `C:\Users\Arjun\polyzero\out\d43\main_run.cmd`, pid at start 45008): the 45 s0 then the 7 s0-2, clocks lifted, Windows CPU-16, programs saved, rows in `out/d43/cpu_lifted{,_ex}/rows.jsonl`, logs `out/d43/cpu_lifted_*.log`, `out/d43/cpu_lifted_status.txt` gets ALLDONE (~7-8 h). Resumable (rerun the .cmd: done (name, seed) are skipped).
- **D43 amendment 2 (advisor):** results depend on the torch CPU **thread count** (kite: CPU-4 .9829 vs CPU-16 .9835, each identical across Windows/WSL), not on the OS -> gate = Windows CPU-16 pinned; **reference = this main run's CPU-16 clocks-lifted programs** (commit to docs/m1_8 with sha256 before the tag; 66 clean rows required); D42(6) bar re-evaluated on it; 3(b1) WSL CPU-16 lifted s0 on the 7 byte-identical (run after the main run, not during Windows timing); 3(b2)/rule 7 CPU-4 = tolerance + (T) diagnostic. Tooling for that (pregate_check reference + sha256 + thread assert + b1/b2/T; pregate WSL CPU-16 step) -> advisor checkpoint before the tag.
- **Next after it:** (1) WSL CPU-4 clocks-lifted timing of the union of the top 6 by stage-E seconds and top 6 by final() seconds (<= 2 jobs; `out/d43/enum_time.py` works in WSL with PYTHONPATH=.); (2) caps per tier `max(current, ceil5(2 x max seconds))` into `refine.enum.max_seconds` / `refine.final_max_seconds`; (3) `pregate.py --device cpu` tooling (+ rename gate45/examples_gate, device/threads checks, tests), advisor checkpoint; (4) in Arjun's idle window: re-time the dish alone (450 s trigger), then tag `m1.8-gate` and the full pre-gate on Windows CPU-16; the pre-gate programs must equal the lifted programs byte for byte. If t1+2 max wall > 450 s -> Arjun decides (D43 amendment 1 (iv)).
- **Idle windows need Arjun** (D43(4)): timing runs only when no game/engine/GPU app runs and no WSL job runs.
- **13 Dec, amendment-2 tooling APPROVED by the advisor** (6a51346, 8418917, 823d3e3; `polyzero/` unchanged): `scripts/lifted_build.py` (lifted-clock builder, measured threads asserted), `scripts/ref_build.py` (assembles `docs/m1_8/ref_cpu16` + bar + D40(1) cap evidence; needs `--builder out/d43/enum_time.py --idle "<Arjun's note>"`), `scripts/pregate.py` steps `examples_wsl16` (3(b1)) and `t_diag` ((T)), `scripts/pregate_check.py` reference-based (sha256 = tag's committed copy, inputs diff over polyzero/targets/examples = identical or cap keys raised only, 3(a) byte-identical, b1/b2/T, reruns printed). Dry run on 6 rows: enum tiny max 34.53 s (horned helmet, 479.6 s wall lifted -> 450 s trigger likely) -> proposal 70; final tiny 6.0 s; worst refine s/eval .14 (< .34). Advisor rules on caps only with all 66 rows + the WSL CPU-4 union; `s_per_eval_cpu4` stays.
- **When the main run prints ALLDONE:** `python scripts/ref_build.py --m1v2 out/d43/cpu_lifted --examples out/d43/cpu_lifted_ex --commit d6c33ca --builder out/d43/enum_time.py --idle "<ask Arjun>"` (Windows clone, or WSL with the out paths under /mnt/c), copy `docs/m1_8/ref_cpu16` into the worktree, commit; then WSL CPU-4 union timing (`scripts/lifted_build.py --threads 4`), cap proposal -> advisor; config commit + tag `m1.8-gate`; pre-gate in Arjun's idle window.

## Earlier resume (13 Dec, step 5 merged; its native-Linux plan is superseded by D43)
- **Branch `wip/m1.8`** = `wip/m1.8-prune` (fast-forward) = M1.8 steps 1+2 + outline/colour cuts + A16 + **step 5 builder-only prune (A17)**. Pushed.
- **Step 5 done (advisor APPROVE WITH CHANGES, all changes made):** the D42(6) bar is met on CPU-4 WSL caps-lifted dev numbers (`docs/m1_8/prune_cpu4.jsonl`, `docs/m1_8/prune_bar.txt`, script `scripts/prune_bar.py`): the 7 examples keep their floors on s0-2 (21/21); the 45 s0: t1+2 reach 30 (= 30 before), ID 32/32, no prop drops > .03 vs M1.7, mean .9266 (>= .891; pre-prune .9271), mean part ratio 1.658 -> 1.548 (21 of 45 pruned, 30 parts). Changes from the review: `tests/test_final_prune.py`, `tests/test_build.py` budget check, budget note in D42 (prune runs outside `budget` like stage E), m1_gate rows record `final_prune_evals/_seconds/_iou_lost`, `scripts/build_nocaps.py` also lifts the stage-E clock. pytest: see the merge commit message.
- **Next = D42(7) on the native Linux machine (GPU RX 9060 XT), NOT on Windows/WSL/Colab:**
  1. Tag the frozen commit (e.g. `m1.8-pregate`) on a clean tree.
  2. Pre-gate run: the 45 GPU s0 via `python -m polyzero.bench.m1_gate --set m1v2 --out out/m18_pregate/gpu_s0` (guard vs M1.7 `docs/m1_gate/gpu_s0.json`: no drop > .03, mean >= .891, t1+2 reach >= 26 (and >= 30 expected); max wall; **no CLOCK** (8 of the 45 hit the stage-E clock on the loaded WSL box: if any hits it natively, fix speed before H1); start_kept/start_refine_passed fields (any kept start with refine passed=False -> add the fallback); final_prune_* fields); the 7 examples GPU s0-2 with floors (`python -m polyzero.bench.build_examples --seeds 0 1 2`); CPU-4 s0 = GPU (`--seeds 0 --threads 4`); CPU-4 rerun of the 6 slowest with the real caps. Any tier 1+2 prop > 450 s -> fix speed first.
  3. Advisor review of the pre-gate results, then the ONE M1.8 gate run on H1 (D41 bar: reach >= 29, ID >= 29, every gate + export, wall <= 600 s; cIoU report-only). H1 isolation still holds until the verdict.
- **Windows/WSL notes (unchanged):** see the 12 Dec night section below. Do not commit `~/pz-cvo`'s `colour_vox.enabled: false` (experiment toggle).

## Earlier resume (12 Dec, night: Arjun stopped the Windows session)
- **Branch `wip/m1.8-prune`** (head = this commit; based on `wip/m1.8` 740f883). `wip/m1.8` = `wip/m1.8-next` = 740f883 = M1.8 steps 1+2 + outline/colour cuts + A16 + D42 changes (advisor APPROVE WITH CHANGES; changes 1-5 done, merged and pushed).
- **Step 5, builder-only prune (38dde58, WIP, not merged):** `search/add.py final_prune()` after the final refine: smallest part first; removed when IoU loss < `prune_iou` .002, search-fitness drop <= `build.prune_fit` 1e-3, full gates pass; total loss per build <= `build.prune_iou_total` .005 (`build.final_prune: true`). Bench rows report `final_pruned`.
  - **7 examples s0 (CPU-4, caps lifted): parts 57 -> 51, max IoU loss .002, 7/7 PASS, no floor miss** (table 8->6, well 17->15, sword 9->8, lamp 7->6). Plan drop rule (any of the 7 loses > .01) not triggered.
  - **The 45: only 6 of 45 done when stopped** (`docs/m1_8/prune_partial_cpu4.jsonl`): parts 71 -> 60 (tank 15->10, robot 13->11), IoU within -.002/+.004 of wip/m1.8-next.
  - **Next:** finish the 45 with the prune (cap-lifted CPU-4 is fine for dev numbers): `scripts/build_nocaps.py m1v2 <name> 0 <out.jsonl>` per prop, 7 in parallel in WSL (see the session's run script idea: xargs -P 7). Then check the **D42(6) prune bar**: the 7 keep their floors (also s1, s2), t1+2 reach on the 45 does not fall (30), no prop drops > .03 vs M1.7 `docs/m1_gate/gpu_s0.json`, mean >= .891, mean part ratio goes down. Then pytest, advisor review of step 5, merge into `wip/m1.8`, add an APPROACHES row (A17) and an IMPLEMENTATION change-log entry.
- **Then STOP for the native Linux machine (D42(7), advisor-required):** freeze a tag, run the pre-gate set there (the 45 GPU s0: guard, max wall, no CLOCK, start_kept/refine passed fields; the 7 GPU s0-2 with floors; CPU-4 s0 = GPU; CPU-4 rerun of the 6 slowest with the real caps; any tier 1+2 prop > 450 s -> fix speed first; any kept start with refine passed=False -> add the fallback). Then the one M1.8 gate run on H1 (D41 bar: reach >= 29, ID >= 29, gates + export, wall <= 600 s; cIoU report-only). The H1 isolation rule still holds: never open targets/h1, out/h1*, H1 sheets before the verdict.
- **Windows/WSL notes:** WSL Ubuntu on this PC has the repo at `~/polyzero` (+ worktrees `~/pz-next` on `wip/m1.8-prune`, `~/pz-m17`, `~/pz-cv`, `~/pz-cvo`, `~/pz-fix`), venv `~/polyzero/.venv` (torch CPU), Blender at `~/polyzero/tools/blender`. WSL is slower than native Linux: the `s_per_eval` clock and the fixed `refine.final_max_seconds` (15/30 s) cap get hit, so use `scripts/build_nocaps.py` (both caps lifted) for dev numbers and never treat WSL/Colab wall times as gate times. CPU-4 = GPU results; Colab T4 = gate GPU results (~3x slower). Push from Windows git (`C:/Users/Arjun/AppData/Local/polyzero`, credential manager works): `git fetch //wsl.localhost/Ubuntu/home/arjun/polyzero <branch>:<branch>` then `git push origin <branch>`.

## Earlier resume (12 Dec, Windows session: WSL Ubuntu on this PC + Colab T4 via the Colab MCP bridge)
- **Branch `wip/m1.8-next`** = `wip/m1.8` + merge of `wip/m1.8-colour` (outline + colour cuts, default "both") + A16 start fix (cherry-pick of `wip/m1.8-startfix`). Worktree in WSL: `~/pz-next`.
- **Bed regression: cause found + fixed (A16, docs/APPROACHES.md).** The start check dropped the smallest parts on any full-gate failure; the bed's start fails `floating_part` only (~1-voxel carve gaps), so the posts were dropped, the canopy stayed floating and the refine's contact term dragged it down (refine IoU .715 -> .512). Rule: if every start failure is in `build.start_keep_codes` [floating_part], keep the start. Bed CPU-4 s0 .520 -> **.873** on A16 alone (base 2379587, no colour merge); on `wip/m1.8-next` (with the merge) **.837**, so the merge costs the bed .036.
- **Outline-only vs both (7 examples, s0):** shape tie (mean .9689 vs .9691), cIoU both .811 vs .788 -> keep "both" (branch default). Outline-only = CPU-4 WSL, both = GPU (Colab T4).
- **Device check:** Colab T4 reproduces the gate machine's GPU s0 exactly (33_standing_torch .945 / 2774 evals / 6 parts), ~3x slower. WSL CPU-4 = GPU as before. WSL timing is not the gate machine's: wall times from WSL/Colab are not gate times (600 s rule = native Linux).
- **A16 affects 24 of the 45 + the well** (first start check floating-only: `docs/m1_8/start_scan_next.json`), so the 45 are being rerun on `wip/m1.8-next` (CPU-4, 6 parallel jobs in WSL, `out/m18_next/cpu4_g*`), compared with `docs/m1_gate/m18_early_gpu_s0.json` (guard: no prop drops > .06).
- **Then:** the 7 examples seeds 0-2 + CPU-4 s0 on `wip/m1.8-next` (Colab GPU s0 running), full pytest, advisor review of A16 + the colour merge, merge into `wip/m1.8`; builder-only prune; the one M1.8 gate run on H1.

## Earlier resume (12 Dec afternoon) (12 Dec, afternoon: Arjun stopped the session to switch to Windows)
- **Early-stop run on the 45 (steps 1+2, d180014, GPU s0): CONTINUE.** Tiers 1+2 reach **30/32** (M1.7 26), ID 30/32, 45 mean IoU **.913** (M1.7 .891), tilted-9 mean **.9425** (M1.7 .8796), 4 props newly reach T (crystal cluster, market stall, desk lamp, axe in stump). Evidence: `docs/m1_gate/m18_early_gpu_s0.json/.log`.
- **One regression to fix before the gate:** 09_four_poster_bed .753 -> .520 (5 parts, not identified). The gate guard says no prop of the 45 may drop > .06. Diagnosis so far: the start is poor in every version (3 parts: canopy + body blobs; start IoU M1.7 .674, steps 1+2 .642, colour branch .661), so the loss comes later (refine/prune/additions). Next: compare the bed's stage reports M1.7 vs d180014; fix by a general rule, not by tuning to the bed (the 45 are regression only).
- **Colour/outline work on branch `wip/m1.8-colour`** (worktree /home/arjun/polyzero-cv, head da3b7dd, not merged): colour cuts (A14) + Arjun's outline cuts (A15); start-only mean on the 7: plain .892, colour .897, outline .901 (same on one-colour props). Not yet checked with full builds.
- **Next steps, in order:** (1) bed regression cause; (2) from the worktree, GPU seed 0 on the 7 for outline-only (`edges` on, `colour_vox.enabled` false) vs both; then the winner on seeds 0-2 + CPU-4 s0; full pytest; merge into wip/m1.8; (3) builder-only prune; (4) the one M1.8 gate run on H1 (bar per D41: reach >= 29, ID >= 29, gates + export, wall <= 600 s; cIoU report-only).
- **Push (Arjun):** `git push origin wip/m1.8 wip/m1.8-colour`.

## Earlier resume notes (12 Dec, ~00:30, paused: usage limit; Arjun asleep)
- **Update 12 Dec (after the limit reset):**
  - The 2 swaps are done (h17_steamroller, h23_barn_with_silo), the advisor approved, and **H1 is frozen: commit 7c16a89, tag `h1-freeze`**.
  - The H1 baseline is running from the worktree /home/arjun/polyzero-h1, logging to `.bench_logs/h1_baseline_gpu_s0.log`, with output in `/home/arjun/polyzero-h1/out/h1/baseline`.
  - **Steps 1+2 on the 7 (GPU, seeds 0-2):** 21/21 pass the gate, but table s1 .935 is below its .95 floor. Cause: the table rail's oriented x cyl beat the box at .567 vs .559. Fix: `orient.margin_iou` .03. The table start is all boxes again and the tests pass.
  - **H1 baseline done** (frozen code, GPU s0): reach **26/32**, ID **32/32**, mean cIoU **.5932**, 0 failures, max wall 165 s. Evidence: `docs/m1_gate/h1_baseline_gpu_s0.*`. **M1.8 gate on H1: reach >= 29, ID >= 29, cIoU >= .6032** (D40).
  - **Builder steps 1+2 committed (d180014):** 7 examples GPU s0-2 21/21 PASS, no floor miss, no CLOCK; CPU-4 s0 = GPU s0; pytest 471 + 1 xfail. Arjun pushed up to 746ba9f; **d180014 and later still need `git push origin wip/m1.8`**.
  - **D41 (Arjun, 12 Dec):** colour is only a part-finding hint (texture = a separate model later); **cIoU is report-only in the M1.8 gate**. Working rule: switch approaches when one is not helping, ask the advisor for alternatives when stuck, log every approach in `docs/APPROACHES.md`.
  - **Early-stop run on the 45** (steps 1+2, GPU s0): `.bench_logs/m18_early_45_gpu_s0.log`, out `out/m18_early/gpu_s0`. The first launch died at 6/45 when the session ended; resumed with `--resume` (same commit). If it dies again: `.venv/bin/python -m polyzero.bench.m1_gate --set m1v2 --out out/m18_early/gpu_s0 --resume`. Rule: continue if t1+2 reach >= 28 or tilted-9 mean >= .8996; stop if reach < 26 or the 45 mean < .886.
  - **(b) colour** on branch `wip/m1.8-colour` (worktree /home/arjun/polyzero-cv, not merged). Advisor review: APPROVE WITH CHANGES (all 7 done: ray-agreement fill, shape-only choice, seen-voxel threshold, over-cap merge, skip, whole flag, tests) -> 0202afe. The region-start approach then helped only the barrel, so per D41 I switched to the advisor's alternative 1: **cuts mode** (efcea43, default `colour_vox.mode: cuts`): colour-boundary layers as cut candidates + colour impurity in the cut gain. Start-only: barrel .945 -> .969, well .864 -> .871 (18 -> 15 parts), never below plain. See `docs/APPROACHES.md` A10-A14 and queued Q1-Q4.
  - **Outline cuts (A15, Arjun's idea: outlines, depth, angles, no colour)**, da3b7dd, `edges:` in config (enabled): start-only mean on the 7 .901 vs plain .892, the same with every prop recoloured to one colour. Default now = colour cuts + outline cuts; pick "outline only" vs "both" by GPU seed 0 on the 7 (well: .858 outline-only vs .850 both).
  - **Next:** when the 45 run ends, from the worktree: `PYTHONPATH=. <venv python> -m polyzero.bench.build_examples --seeds 0 1 2` (GPU) then `--seeds 0 --threads 4`; floors, no CLOCK, CPU-4 = GPU; full pytest in the worktree; then merge wip/m1.8-colour into wip/m1.8.
  - **Deferred (Judge change -> Arjun):** the per-shell floating-part check (array copies), until after the M1.8 gate.
- **Branch wip/m1.8.** The M1.8 builder work (steps 1-2) is uncommitted in the working tree and is also backed up on branch **wip/m1.8-builder-wip** (one commit on top of wip/m1.8). Don't merge it before tag `h1-freeze`.
- **Done:**
  - **Step 1, binary cuts.** Necks were added as cut candidates, `cut_candidates` is 12 (6 lost the well), and there is a new `carve.label_sparse`.
  - **Step 2, oriented prims** (`search/orient.py`, `tests/test_orient.py`). The axis comes back exact; radius is +0.3-0.9 voxel per side; length is at most +1.5 voxels.
  - **Decomposition speed-up**, same output on 6 of the 7 examples. The well differs because `_wrong` now counts all of a taper > 1 prim (a bug fix; well start .842 -> .879). Barrel went from 15 s to 9.5 s.
  - **Step 3 (thin split) is not needed.** 1.5-2.4-voxel tilted rods on a box come back as tilted cyls (axis error <= 0.1 deg).
  - **The 2-spheres test is a strict xfail** (known limit).
- **The step-1-only GPU run on the 7** (seeds 0-2) is in `.bench_logs/m18_step1_gpu_examples.log`. Everything was PASS up to sword s0 when I paused; check the rest. Steps 1+2 together still need the 7 on GPU seeds 0-2 and CPU-4 seed 0.
- **H1:** 32 props written to targets/h1/ (untracked; also on the backup branch).
  - The advisor's freeze review: APPROVE WITH CHANGES. Tier 2 has 5 near-axisymmetric props, against 1 in the 45 (in M1.7 those reached T 5/5, so H1 would be easier).
  - `orbit_selfsim` and the `axisym` quota (+-1 for t1, +-2 for t2) are committed (bench only). H1 now prints `axisym t2 5 vs 1 MISS` -> SET NOT READY.
- **Exact next steps:**
  1. **Swap 2 props.** A fresh writer subagent swaps 2 tier-2 near-axisymmetric props, preferably from h17/h23/h31 (a structural cluster), for props in the same categories, with no arrays if possible.
     - Keep the quotas that are at their limits: t2 tilted 6, open_frame 7, parts mean <= 6.
     - Re-run `python -m polyzero.bench.heldout --folder targets/h1 --export --write`.
     - In targets/h1, run `sha256sum h[0-9]*.yaml difficulty.yaml features.json > MANIFEST.sha256`.
  2. **The advisor re-checks.**
  3. **Freeze commit.** Run `git add targets/h1 tests/test_h1.py` only. `git diff --cached --name-only` must list exactly 36 paths. Commit, then tag `h1-freeze`.
  4. **H1 baseline.**
     - Run `git worktree add /home/arjun/polyzero-h1 h1-freeze`.
     - From the worktree root, `/home/arjun/polyzero/.venv/bin/python -c "import polyzero; print(polyzero.__file__)"` must print the worktree path. The editable install points at the main tree.
     - Then run `POLYZERO_BLENDER=/home/arjun/polyzero/tools/blender/blender <venv python> -m polyzero.bench.m1_gate --set h1 --out out/h1/baseline --export` on GPU, seed 0.
     - The run header must say commit `h1-freeze`, not dirty, and list bench files only. Copy the JSON and log into docs/m1_gate/.
  5. **Builder.** Commit the builder code from the working tree, run the steps 1+2 checks on the 7, then the early-stop run on the 45 (D40 numbers).
  6. **Docs.** Add the IMPLEMENTATION change-log entry for all of the above.
- **Isolation:** still never open the H1 YAMLs, out/h1_preview or the contact sheets until the M1.8 gate verdict.
- **Arjun:** the work stays Claude-only (Opus mainly; Sonnet when the limit is low). Arjun pushes with `git push origin main wip/m1.8 wip/m1.8-builder-wip --tags`.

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
