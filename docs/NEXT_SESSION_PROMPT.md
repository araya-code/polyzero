# PolyZero: full handover for the next Claude session (written 15 Dec 2026 ~09:00 IST)

> **15 Dec ~19:45:** section 6 is out of date. The current state is the top RESUME HERE block of docs/HANDOFF.md;
> the multi-model rules are in AGENTS.md and docs/MODEL_ROTATION.md. The rules (R1–R14, environment) below still hold.

Arjun is logging out of this Claude account and continuing with another one, on the **same Linux PC** and the same model
(Opus 5.5). This file is the single source to continue **exactly where the last session stopped**, with the same rules,
the same environment and the same results.

**How to start:** open a Claude Code session with working directory **/home/arjun/polyzero-m2**, then paste:

> Read /home/arjun/polyzero-m2/docs/NEXT_SESSION_PROMPT.md completely and follow everything in it. Continue the work
> from section 6 ("Exactly where we stopped").

---

## 1. Who and what

### The project
PolyZero is the best **untextured, flat-colour, low-poly 3D maker**:
- it beats market tools (Meshy, Tripo, …) in that niche;
- it runs **locally on any PC**, including weak/no-GPU machines (CPU paths always kept, light dependencies, D29);
- inputs: text, one image, or 1/2/4/6 views;
- outputs: PolyIR programs (YAML), built by a geometry kernel and scored by a Judge;
- the design is AlphaZero-style: a policy/value network ("PolyBrain") plus search plus self-play, held to Judge gates.

### Arjun
The owner. He is a student in his last semester, with about 3–5 months before he must take a job. He pays for Claude
himself. PolyZero is his first AI model. He sees it as Opus 5.5's legacy, a tool that should still run and improve itself
for years.

The order of work:
1. finish PolyZero v0.1 first;
2. then characters (Track C, after M3);
3. then texture and animation plugins;
4. Rust core after completion.

### Claude's role
**Claude is the senior partner.** Decide like a senior engineer and push back with reasons. Explain simply, keep messages
short, and never pretend progress.

## 2. Binding working rules (all of them; Arjun set each one)

1. **Autonomy.**
   - Work autonomously until Arjun says stop, and never leave the PC idle.
   - If he does not answer a decision within **30 minutes**, take the best decision (advisor first where the rules
     require it), record it in DECISIONS/HANDOFF, and keep going.
   - Never end a turn just to ask a question while work remains.
2. **Advisor.**
   - Use the `advisor` agent (defined in `.claude/agents/advisor.md`) at real decision points: plans, stop points,
     gates, or when stuck after 2–3 tries.
   - **Always pass `effort: "xhigh"`, never "max".** Batch questions into one review.
3. **D53 rules R1–R14** (docs/DECISIONS.md D53) are binding. The key ones:
   - R1: never lower a bar to pass;
   - pre-register before measuring;
   - every speed change is exact, with the old path kept;
   - the exact verifier (kernel + judge) is always the final check;
   - R5: canaries in every training run, frozen with a sha, never trained on; a miss stops the run;
   - R6: regression sets before replacing a model;
   - R7: held-out isolation, never relaxed;
   - R9: every failure mode that can corrupt data, the verifier, a gate or held-out isolation gets a test;
   - R11: provenance in every record;
   - R12: time box plus a pre-registered fallback;
   - R13: data = what is built (width normal form).
4. **Git.**
   - Commit with the trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
   - Use wip/* branches only. **No force-push.**
   - **Never handle Arjun's credentials.**
   - **Push only when Arjun asks.**
5. **Waiting on jobs.**
   - Wait for a background job by PID (`while kill -0 PID; do sleep 30; done`), **never `pgrep -f`**: the project hook
     `.claude/hooks/no_pgrep_wait.py` blocks it, because a self-matching loop once wasted 3 h.
   - Track every detached job with a background watcher. Detached jobs do not show in the app's task panel.
6. **STRICT RULE, a progress check every 30 min.** Arjun set this on 15 Dec, after 3.5 h were lost to a ROCm deadlock.
   - Every background job is checked at least every 30 min for **PROGRESS** (its log grows), not only that its PID is
     alive.
   - Launch every long job with a watcher:
     - `scripts/ops/watchdog.sh LOG PID...`: exit 3 = STALL, the log did not grow for 30 min;
     - for silent jobs, `scripts/ops/cputick.sh LOG PID...` writes CPU ticks into a LOG for the watchdog;
     - for subagent transcripts, `scripts/ops/filewatch.sh MAXH MARKER|- FILE...` (follows symlinks).
   - On a stall: inspect at once (threads, wchan, log), then kill and fix.
7. **Hide the GPU for CPU jobs and pytest.**
   - Always run them with `CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=` and wrapped in `timeout`.
     Two pytest runs that initialised ROCm hung in `kfd_wait_on_events` for 3.5 h.
   - Only real GPU training uses the GPU.
8. **Timing runs.** They run **alone** (load < 1), with no pytest or other PolyZero jobs alongside. **At most 2 CPU-4
   jobs at once.**
9. **Held-out isolation (D45 R7).**
   - **Never open `targets/h1` or `targets/h2` files**, and never read the raw rows or log of an H1/H2 run.
   - Only `scripts/h2_aggregates.py`-style outputs and counts may be read.
   - **Arjun runs H1/H2 scripts himself.** Claude writes them so that they print counts only.
10. **No wasted time.** Rigour only where it protects the model or the gate's validity; minimum effort everywhere else.
11. **Approach log.** When an approach does not help, switch approaches and log the outcome in `docs/APPROACHES.md`.
12. **Model quality.** Never trade model capability for convenience. Generators cover **all 4 families**
    (medieval_fantasy, buildings_structures, nature, scifi_vehicles); characters come later (Track C).
13. **Colour.** It is only a structure hint for geometry; cIoU is report-only.
14. **Usage limits.** Claude-only work: Opus mainly, Sonnet at a low limit. When the usage limit runs low: commit
    everything, update the HANDOFF resume point, and give Arjun one push command (unless he asks you to push).

## 3. Environment (same PC; do not change any of it without a reason recorded in DECISIONS)

### Machine and OS
- Native Linux (kernel 7.0.0-48-generic).
- Ryzen 9 5950X (16 cores / 32 threads), 30 GB RAM.
- AMD RX 9060 XT, 16 GB VRAM, ROCm.
- Disk `/`: 116 GB free on 15 Dec. Keep **≥ 40 GB free** (advisor item 14).

### Toolchain
- **Python:** `/home/arjun/polyzero/.venv/bin/python`, Python 3.14.4, torch 2.14.1+rocm7.2, numpy 2.5.5. The same venv
  serves every worktree.
- **Rust:** rustc 1.100.1, via `~/.cargo/bin/cargo` (rustup minimal; PATH is not modified). If `~/.cargo/bin/rustc` is
  missing, ask Arjun before reinstalling. The native library is in `native/` (C ABI via ctypes).
- **Blender:** 5.3.1 at `/snap/bin/blender`, used for the Blender parity checks.

### Environment variables for runs
- Every run: **`PYTHONHASHSEED=0`**. Gate and reference scripts refuse to run without it.
- CPU timing runs: `CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=` and **`OMP_NUM_THREADS=4`**
  (CPU-4). The CPU-16 gate uses 16.
- Kernel arm for the M2 search: `BuildCache(cfg, prefix=True, native="scalar")`, the scalar control arm
  (polyzero/kernel/scalar_arm.py). The numpy kernel stays the reference. The Rust raster keys are kept
  (`native=True` in `rasterise_many`). The Rust op layer was **not kept**.
- `POLYZERO_NATIVE=1` / `=0` select the native path in pytest (both must pass).

### Repository and worktrees
- GitHub: `https://github.com/arjunsinghmehrsort-cell/polyzero.git`. Arjun's credentials are already configured; never
  touch them.
- Worktrees (`git -C /home/arjun/polyzero-m2 worktree list`):

  | path | branch | purpose |
  |---|---|---|
  | **/home/arjun/polyzero-m2** | **wip/m2** | **all current work (M2)** |
  | /home/arjun/polyzero | wip/m1.8 | M1.8, finished (PASS). The old Claude session started here, so its memory lives at ~/.claude/projects/-home-arjun-polyzero/memory/ |
  | /home/arjun/polyzero-h2base | wip/h2-base | H2 baseline scripts (h2_aggregates.py) |
  | /home/arjun/polyzero-jv1 | wip/m2-judge-v1 | Judge v1 (merged into wip/m2, tag judge-v1) |
  | /home/arjun/polyzero-h1, -diag, -cv | (detached / old) | historical; do not use |

- Step-6 writer directories, **outside git** (plain exports): `/home/arjun/gen-writer-medieval-a` and
  `/home/arjun/gen-writer-nature-a`. Backups of their work are in `docs/m2/step6/writer_wip/*.tar.gz`.

### Claude memory
The old session's memory lives at `/home/arjun/.claude/projects/-home-arjun-polyzero/memory/`. A session started in
`/home/arjun/polyzero-m2` uses a different memory folder, so **a full copy is in `docs/handover/memory/`. Read
MEMORY.md and every file there.**

### Project hook
`.claude/settings.json` registers the PreToolUse hook `no_pgrep_wait.py`. The `advisor` agent is defined in
`.claude/agents/advisor.md`. Both are in the repo.

## 4. Read first, in order
1. This file, all of it.
2. `docs/HANDOFF.md`, section "RESUME HERE (15 Dec ~09:00)".
3. `docs/DECISIONS.md`: D45 (M2 plan + H2 freeze), D47, D50, D51, **D52 with all its amendments**, the row **"D52 STOP C
   re-measure (run named)"**, and **D53 (rules R1–R14)**.
4. `docs/m2/stop_c/advisor_stopc2_review.md`: **items 6–15 are the binding step-6 rules.**
5. `docs/m2/step6_plan_draft.md`, `docs/m2/step6_writer_prompt.md`, `docs/m2/step7_plan_draft.md`.
6. `docs/M2_PLAN_DRAFT.md`: steps 5–8, STOP D, and the M2 gate.
7. `docs/m2/o2/o2_log.md` (O2 history), `docs/APPROACHES.md` (Q9, Q10).

## 5. State of M2 (what is decided and done)

### O1, O2, run 2 and STOP C (done)
- **O1 width normal form and width-fit mask: done.** See `polyzero/kernel/width_nf.py` and `polyzero/model/width_mask.py`.
- **O2 (Rust op layer):**
  - run 1 gave well 1.58 / watchtower 4.01; run 2 (valid, arm-neutral) gave 1.83 / 4.69;
  - the keep rule (≥ 2.0 on both) failed, so **NOT KEPT. This is final for this box.**
  - The Rust raster keys stay kept.
  - The shared cuts K1–K4 (PartMesh reuse, analyse fast path with marshal v2 keys, layout memo, marshal part key) are
    in the search/BuildCache path. They are proven equal to the pre-cut path (scripts/o2_cuts_check.py,
    tests/test_build_cuts.py).
- **STOP C re-measure result:**
  - band 328–595 → **20 % share; M2 trunk = nano15.** Large is not in M2.
  - Contingencies:
    - the scalar arm fails 9(v) → nano5;
    - the Rust raster is dropped → nano10;
    - both → nano5 / FAIL;
    - see `docs/m2/stop_c/stopc2_run/verdict_contingency.json`.
  - **9(v) identity** (policy-builder outputs on the 45, scalar vs numpy, byte identity) runs at the first usable
    step-7 checkpoint, before step 8.
  - Regression rule: re-run the chosen p48 spike after any change to the leaf path.
  - Gate (b): mean wall ≤ 89.4 s.

### Step 6 (in progress): all kinds + dataset v0
The binding rules are advisor items 6–15 in docs/m2/stop_c/advisor_stopc2_review.md.

**Writers:**
- 2 per family, 6 kinds each, in 4 waves:
  1. {medieval-A, nature-A};
  2. {buildings-A, scifi-A};
  3. {medieval-B, nature-B};
  4. {buildings-B, scifi-B}.
- B writes the family's held-out kind.
- The A/B kind split comes from `scripts/gen_writer_prompt.py`:
  - A = the first 6 non-pilot train kinds of the family in docs/m2/kinds_v1.yaml;
  - B = the remaining 5 plus the held-out kind.
- Each writer is a fresh **general-purpose** subagent, launched in the background. Its prompt comes from
  `scripts/gen_writer_prompt.py FAMILY A|B DEST > prompt.md`.
- DEST is a plain export: `scripts/gen_writer_export.sh DEST REV`. Wave 1 base REV = **591cd80**. A B writer's export
  must be made **after** its A writer is merged, so it contains A's kinds.
- Subagent shells start in /home/arjun/polyzero, so the prompt makes them prefix every Bash call with `cd DEST && ` and
  use absolute paths.

**After a writer finishes:**
1. Run `scripts/gen_writer_audit.py TRANSCRIPT.jsonl DEST SLUG`. It must exit 0: a mechanical tool-log audit for
   isolation.
2. Review its report and contact sheets.
3. Run `scripts/gen_writer_merge.py FAMILY A|B DEST --base REV`. It refuses if anything outside the write paths
   changed. It copies kinds/parts/tests and the evidence, and regenerates the registry.
4. Run the report (`python -m polyzero.gen.report`) and pytest, then commit.

**Grammar and writer bars:**
- `grammar.py`, `report.py` and `gen/__init__.py` are **frozen for writers**.
- Grammar changes requested by writers are made **between waves by a fresh isolated subagent, never the main
  session**. Accepted only if `scripts/gen_kind_hashes.py compare` shows every merged kind's hashes unchanged (pilot
  record: `docs/m2/step6/kind_hashes_pilot.json`; record a new one after each merge).
- Bars:
  - yield ≥ 90 % per cell over 200 seeds;
  - codec 100 %;
  - hard-structure shares pooled per writer;
  - coverage at family level;
  - Blender parity ≥ 20 per kind.

**Contamination** (`scripts/gen_contamination.py`):
- Definition: D40 distinctness both ways (heldout.cross, 8 orbit views, res 128, **drop at ≥ .80**), or a width-NF
  canonical hash match. Drop, never perturb; fill from the next seeds of the same cell.
- Stage A (own-rig bit-packed popcount) is **exact**: max |A − exact| = 0.0 over 25,397 pairs
  (docs/m2/step6/contam_calibration.md). Stage B (exact) is still kept for A ≥ .77.
- `--refs seen` (the 45 + 7) is run by Claude.
- **`--refs held --folders targets/h1 targets/h2 --drop F --sealed F` is run by Arjun.** It prints family counts only.
- A kind with > 10 % dropped → advisor. Treasure_chest is expected around 11.8 % (vs `crate`): flag it.

**Dataset** (`scripts/build_dataset_v0.py`):
- `candidates`: full gates + width NF + codec round trip, dedupe, held-out kinds 1k each, canaries R5.
- Then the contamination drop files.
- `final`:
  - splits by seed `s mod 40`: 0–35 train, 36 val-A, 37 val-B, 38–39 test;
  - mix: uniform over kinds, then over budgets; plain quota capped at distinct hashes;
  - manifest with shas.
- Store target: 80k programs; nested 10k/20k/40k/80k subsets.
- **No real training before the v0 manifest sha is frozen.** A GPU shakedown on wave-1 data is allowed; its weights are
  deleted.
- Tests: `tests/test_dataset_v0.py` (5 pass).

### Step 7 (next): train nano5/10/15 under one protocol
- The plan draft is `docs/m2/step7_plan_draft.md`.
- **Its advisor review did not finish** (the usage limit hit at ~04:10). Re-run it (section 6).
- Key open item: **the actions_v1 codec numbers were never frozen.** The code still has translate = 64 bins; the STOP C
  proposal (coarse 64 + fine 32, size 128) exists only as `STOP_C_PROPOSAL` in brain.py.
- Plan item (B): add "current part so far" tokens.

## 6. Exactly where we stopped (15 Dec ~04:10 IST: usage limit; nothing is running now)

1. **Wave 1 writers were cut off by the usage limit.** Their agents cannot be resumed from a new account.
   - **medieval-A** (`/home/arjun/gen-writer-medieval-a`, slug `medieval_a`):
     - all 6 kind files exist: candelabra, cauldron, shield, throne, weapon_rack, wooden_cart, plus parts_medieval_a.py;
     - **no tests/test_gen_medieval_a.py yet**, and the report/bars were not finished;
     - `gen_writer_merge.py --check` passes.
   - **nature-A** (`/home/arjun/gen-writer-nature-a`, slug `nature_a`):
     - 3 of 6 kinds exist: broadleaf_tree, dead_tree, palm_tree;
     - missing: **bush, rock_arch, rock_cluster**.

   **Next action:** launch one fresh writer subagent per directory (general-purpose, run_in_background):
   - prompt = `docs/m2/step6/prompts/prompt_<slug>.md` (identical to the original), plus one added paragraph: "Your
     directory already holds your earlier partial work (listed above). Read it, keep what is good, finish the
     remaining kinds, tests, report and bars, and finish with the full report."
   - Put a `scripts/ops/filewatch.sh 12 - <transcript>` watcher on each.
   - Audit, review and merge as in section 5. Then wave 2.
2. **Step 7 advisor review:** re-launch the advisor (xhigh) on docs/m2/step7_plan_draft.md, output to
   docs/m2/step7_advisor_review.md. The questions are listed in the plan's section 3.
3. **Dataset smoke test:** the first smoke run of `build_dataset_v0.py` exited 1 (its log was lost when the scratchpad
   was cleared). A second smoke run was started at ~08:55 into `out/step6/ds_smoke/` (log `out/step6/ds_smoke.log`).
   Check its log. If it failed, fix the bug before wave-1 data is built. Command:

   ```bash
   cd /home/arjun/polyzero-m2 && CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 OMP_NUM_THREADS=1 timeout 1500 /home/arjun/polyzero/.venv/bin/python scripts/build_dataset_v0.py candidates --out out/step6/ds_smoke --train 90 --workers 2 --plain-probe 10 --allow-missing
   ```

4. Then: waves 2–4 → family-level coverage and shares vs the 45 → `--refs seen` contamination (Claude) → **ask Arjun to
   run the held contamination** → dataset final + manifest freeze → step 7 (codec freeze first) → STOP D → 9(v) → step 8.

## 7. Everything changed in the last session that can affect results
All of it is committed on wip/m2. Newest first:

| commit | what |
|---|---|
| cdff87e | scripts/gen_kind_hashes.py + docs/m2/step6/kind_hashes_pilot.json (grammar-change acceptance) |
| 769bf0c | scripts/gen_writer_merge.py (merge gate) |
| a53daa0 | scripts/build_dataset_v0.py + tests/test_dataset_v0.py |
| c756d41 | docs/m2/step7_plan_draft.md |
| af8a06a | HANDOFF resume point |
| 78cabb0 | contamination calibration evidence (stage A exact) |
| d86b2fb | scripts/gen_contamination.py, scripts/ops/filewatch.sh, pilot contamination docs/m2/step6/contam_pilot_45_7.json |
| 591cd80 | gen_writer_export strips H1/H2 prop names from config comments (**wave-1 base REV**) |
| 3a97125 | writer prompt template + gen_writer_prompt.py + gen_writer_audit.py |
| bc0452b | D52 STOP C result recorded (20 % share, nano15) |

Before those, the run 2 / O2 cuts commits are recorded in docs/m2/o2/o2_log.md.

Code paths that change numbers:
- `polyzero/kernel/build.py` (K1–K4 cuts, search path only);
- `polyzero/kernel/scalar_arm.py`;
- `native/` (Rust raster);
- `polyzero/kernel/width_nf.py`;
- `polyzero/model/width_mask.py`.

The reference kernel (numpy) and the Judge v1 (tag judge-v1) are unchanged.

## 8. Things only Arjun does
- Push (or tell Claude to push).
- Run every H1/H2 script: `gen_contamination.py --refs held ...`, h2_aggregates, the H2 rescore
  (docs/m2/judge_v1/h2_rescore_plan.md, still owed).
- Approve new dependencies or toolchain installs.
- Make AI images for the image-input benchmark later (D32), not as training data.
