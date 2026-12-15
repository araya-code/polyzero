# PolyZero — HANDOFF

**Project:** PolyZero — an open-source, AlphaZero-style AI that builds clean, flat-coloured low-poly 3D models in Blender from a text prompt or image, and improves itself by search + self-play. Owner: Arjun (Sharv Studio). Licence: Apache-2.0.
**North star (Arjun + Claude's shared plan, Claude's design):** the best untextured, flat-coloured low-poly 3D model maker — better than Claude and every market tool (Meshy, Tripo, …) in this one niche, hard to beat there — running locally on any PC (D29). Judge every change by: does it make the low-poly output better, or keep it running on any PC?
**Design doc (source of truth):** https://claude.ai/artifact/ENcKRehCa5bUKSQ8quniTt (key parts copied into IMPLEMENTATION.md).

## RESUME HERE (16 Dec ~01:20, Claude Opus 5.5, senior thread in T3 Code) — START HERE
Start prompt: docs/START_PROMPT.md. Senior loop: docs/DELEGATION.md; its **Token order** is strict (Arjun): Opus is the last
model to run out; Codex and Gemini do the work and the first review; Sonnet only when both cannot, one at a time. PC fully
ours until Arjun says he is using it: up to 6 workers / 5 CPU-4 jobs. wip/m2 is pushed to origin after every merge.

**Work never stops until Arjun says stop (16 Dec 01:15).** A slot that frees gets the next queue entry.

**State 16 Dec ~01:45 IST.** New order (Arjun): free models, Gemini (TWO accounts: `antigravity`, `antigravity_2`), Codex, Sonnet, Opus;
effort by need. Gemini account 1 is at its 5-hour limit (back 05:50; wake-up at 05:56). Account 2 is fresh.

**Running (T3 child threads of the senior thread; their completion wakes it):**
- `fix_samples_labels`: MERGED 02:10. `fix_gate_data` runs, `fix_trainers` waits for it (docs/m2/step7_bughunt.md).
  **No real step-7 run and no dataset `final` before its three fix tasks are merged.**
- `gen_report_merge`: MERGED. It refuses part runs without stored code hashes, so wave 2 (older report.py) gets its 200-seed report in the repo
  after the merge; from wave 3 on the writers' parts can be merged.
- Writer buildings-A (Sonnet high), /home/arjun/gen-writer-buildings-a, base c9f5752.
- **medieval-A MERGED 16 Dec ~05:20** (registry 10 kinds; its full tests 120 passed with Blender, old kinds' hashes unchanged). nature-A: both reports pass, its
  full tests run from the senior's shell since 05:15; then merge with --base 591cd80 (delete docs/WRITER_PROMPT.md and .pytest_cache, put test_gen.py back).
- **Workers of scifi-A, nature-A and medieval-A have ended (02:45).** Opus looked at all eight sheets: shapes ACCEPTED (shield, rock_arch, palm_tree, six
  sci-fi kinds). Isolation audit PASS for the five Gemini logs and the old Claude log (flags: a division sign, a sed pattern, two logs cut by the limit).
  Their 200-seed reports run from the senior's shell since 02:41: shield (gen-writer-medieval-a/out/gen_medieval_a/dev/part_1_shield_v2), palm_tree then
  rock_arch (gen-writer-nature-a/out/gen_nature_a/parts), mech_walker, planetary_rover, hover_car, cargo_freighter, starfighter (gen-writer-scifi-a/out/gen_scifi_a/parts).
  Then per set: merge the parts (medieval out/gen_medieval_a/tools/merge_report.py, nature out/gen_nature_a/dev/merge_report.py, scifi
  out/gen_scifi_a/dev/summary_check.py), full pytest of the set with POLYZERO_REQUIRE_BLENDER=1, merge into the repo. scifi-A also needs a first
  review by Codex (after 05:55). Known small thing: starfighter with two guns per wing offsets the second along world x, not along the wing.
- Practice run of rehearse_step7: stopped 02:06 (old training code, PC overloaded). Run it again after the three fixes are merged: `--workers 8` at most.

The watcher runs on Gemini account 2, low (moved 01:40; when that account is at its limit move it with t3_thread_configure).

**fix_gate_data** (worktree ~/.t3/worktrees/polyzero-m2/t3-77f599e8-79b23dac5f784f2e): code written, worker cut off by the limit at 04:03 before its
mutation checks and the before/after yield. Opus has read the WHOLE diff (good) and fixed one test; all 60 tests of the changed files pass.
Open: Codex sol medium with docs/m2/tasks/review_fix_gate_data.md (shared checkout), then merge_task.sh. Measure the speed of
one candidate job on the native raster afterwards (fence_section took 16 s a program on the full PC, torch raster).
**Next burst (05:56):** `fix_trainers` (after fix_gate_data is merged), everything that was cut off, reviews of finished tasks, then wave 3.

**Wave 1 isolation ruling (Opus, FINAL, 16 Dec):** all six writer logs of nature-A and medieval-A (two earlier sessions and
the last one each, 560 calls) were audited. Every flag was read; none is a read outside DEST: division signs and sed patterns
taken for paths, box heights named h1/h2, ToolSearch / Monitor / TaskStop calls inside DEST, and the allowed Blender written
as .venv/../tools/blender/blender. **Isolation PASS for both.** After a good first review: in each DEST delete docs/WRITER_PROMPT.md (the
senior put it there) and .pytest_cache, put tests/test_gen.py of 591cd80 back (missing in both), then
gen_writer_merge.py nature A / medieval_fantasy A DEST --base 591cd80, gen_kind_hashes.py, pytest, push.

**Wave 1 review (Gemini first, then Opus on the sheets, 16 Dec ~01:30):** numbers of both sets recomputed and equal, 720 of 720
regenerated rows equal, codec 100 %, all bars met. Sent back for shape: rock_arch, palm_tree, shield. The other nine kinds
are accepted. The bounded redraw (4 draws, same stream) in four nature kinds is accepted: first-draw failures are at most
3.3 % (10 of 300, rock_arch), so no yield bar depends on it. After each wave is merged, run the 200-seed report once in the repo.

**Watcher:** scheduled task f8d69387-871d-4d50-90ee-16717cf73a13, every 30 min, own T3 thread, Gemini low; writes
out/ops/progress.md and must report every WASTING / STUCK / WRONG task (strict rule, docs/WATCHER.md, DELEGATION.md). A new senior thread must put its own
thread id in docs/WATCHER.md. Pause it when nothing runs.

**Merged this evening:** writer_audit_multi (gen_writer_audit.py --format claude|codex|gemini; now also catches `..`, `~`, bare cd), compact_transcript (`compact.py --transcript LOG.jsonl`: a worker's whole session 18-34x smaller), d55_select (scripts/d55_value_weight.py applies D55; needs a trained LeafHead and a 9(v) PASS first), beam_value (beam ranks by logp + w * V; w = 0 identical to before), compact (scripts/ops/compact.py: read rows, JSON and logs through it, 808 KB of rows -> 1.6 KB), identity_9v (scripts/identity_9v.py; only the full m1v2 set gives a counting verdict), train_speed (GPU nano15 bf16 1060 samples/s at batch 256, was 391-505), shakedown, beam (+ two senior fixes), canary_corrupt, T3 environment (t3.json, sparse worker
worktrees, preflight, guard test), exact prefix build in build_prefix (prefix inputs about 1.8x faster, byte-identical).

**Queue (start the next one when a slot frees):**
1. After wave 1 is merged: the practice run on the GPU (rehearse_step7, all merged kinds, nano15) in a detached clean
   worktree /home/arjun/pz-rehearsal, overnight; weights deleted at the end. Never a result, never stop_d.py.
2. scripts/raster_judge_equiv.py full run (every registered kind, so after the last wave is merged; before the dataset).
   codec_field_stats on the full pool -> size_lo -> codec_bakeoff (D54), Opus only.
3. Wave 3 (medieval-B, nature-B) from a base that holds wave 1. identity_9v with a real checkpoint: after step 7.
4. Senior: value_weight rule is DONE (DECISIONS D55). Still open: S for the real
   step-7 runs, after a GPU shakedown on real wave data. 5. p48 regression again after beam_value (timing run, alone, load < 1).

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
