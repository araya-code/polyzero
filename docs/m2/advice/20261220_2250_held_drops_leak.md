FINAL (Claude Opus 5.5, advisor, 20 Dec 2026 ~23:20 IST): ruling on docs/m2/advice/q_held_drops_leak.md

## Verdict
1. **Option B, amended ("B+M").** This means a sealed pipeline, a split manifest, and a written rule against reconstructing the
   held-drop set. **A is rejected.** A is weaker than stated: `final`'s own manifest leaks per-kind held counts that agents would
   read during the freeze review. `excluded_per_kind.contamination` is seen + held, and the seen part is public, so subtracting
   gives the held part. The `shell_filter[cell].total` values count rows per cell, and these grow with each held-pass top-up.
   **C is rejected.** Loaders regenerate programs from (kind, budget, preset, seed), and the split is `seed mod 40`.
   The generators are deterministic and public, so any id masking can be undone by regenerating and matching NF hashes.
   That costs loader changes and gives no real protection.
2. **Two-pass top-up: ACCEPTED, with conditions (below).** One condition blocks the current plan. The HANDOFF 21:40
   held command covers `programs_ok` + `topup1` only, which misses 777 ok rows from passes 2-13. Those rows could be
   selected without a held check, which would be a direct leak into training. That command and the 17:50 one are SUPERSEDED.
   Do not run them.
3. **Before `final` and the freeze:** the seen >10 % ruling (not raised yet), the pre-held state record, the driver with
   its tests and a rehearsal, D60, and `.ignore`/AGENTS. The freeze itself needs a separate FINAL ruling after the run.

Evidence I checked myself (seen data only):
- 303/303 cells have contiguous seed streams with no repeats (candidates + topup.jsonl).
- Seen coverage is exact: 122,072 ok rows (119,674 candidates + 2,398 top-up), all checked, 2,762 drops, all of them ok rows.
- gen_contamination.py has not changed since c54299e, which is the code of every seen run.

## Why the two-pass top-up is equal to one pass
`select` keeps, per train cell, the first q surviving rows in seed order. A row past the quota never claims a hash.
A drop is a per-program predicate. Rows are a pure function of the job: the hidden path is numpy in topup and native in
candidates, and D57 shows they are equal. Topup continues from max seed + 1 and carries the cell's hashes, within the
same 5 x quota cap. So the final set is a function only of (drops, quota, cap, the stream), not of how many passes
extended the streams. This holds only if **every ok row that `final` can see has a seen verdict AND a held verdict**.
The driver must assert that (check I1).

## Task list
1. Senior: commit `docs/m2/step6/pre_held_state.json`. Fields:
   - sha256 of out/dataset_v0/{candidates.jsonl, canaries.jsonl, candidates_meta.json, topup.jsonl} and of the 14 files
     out/contam_v0/seen_drop*.jsonl;
   - the pinned worktree commit (/home/arjun/polyzero-dsrun, clean);
   - the sha of m2 scripts/gen_contamination.py;
   - ok-id count 122,072.
2. Senior: D60 row in DECISIONS.md: this ruling, pre-registered before the held run. Add `out/sealed/` to `.ignore`.
   In the AGENTS.md held-out isolation line, add `out/sealed/` next to targets/h1|h2 and `--exclude-dir=sealed` to the grep.
3. Worker (Codex, medium; this is critical code, so Opus reads it in full): `scripts/dataset_v0_sealed.py` +
   `tests/test_dataset_v0_sealed.py`. The worker must not edit build_dataset_v0.py or gen_contamination.py. Both are in
   `_code_shas` and are the code of the seen runs.
4. Worker: in tests/test_dataset_v0.py, add a **two-pass test**:
   - Setup: short streams, then `topup_rows` with drops D1, then `topup_rows` again with D1 ∪ D2 (D2 hits rows from pass 1
     and from candidates).
   - Assert: the result equals the long stream + `select` with D1 ∪ D2; no seed evaluated twice; the rows are contiguous.
   - Mutation check: computing `nxt` from the max ok/selected seed, or not carrying `seen`, must fail the test.
5. Senior: rehearsal (see Verification), then hand the command to Arjun.

## Driver spec: `scripts/dataset_v0_sealed.py` (Arjun runs it from /home/arjun/polyzero-m2)
```
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 OMP_NUM_THREADS=1 \
/home/arjun/polyzero/.venv/bin/python scripts/dataset_v0_sealed.py --pinned /home/arjun/polyzero-dsrun \
  --public out/dataset_v0 --seen-drops out/contam_v0 --state docs/m2/step6/pre_held_state.json \
  --folders targets/h1 targets/h2 --sealed-dir out/sealed/dataset_v0 --release out/dataset_v0/final \
  --contam-workers 14 --topup-workers 8 > out/ops/sealed_run.log 2>&1
```
**S0 refusals.** The driver refuses to start if any of these holds:
- the shas or the pinned commit differ from `--state`;
- the pinned worktree is dirty;
- the m2 gen_contamination.py sha differs;
- `--sealed-dir` or `--release` exists without `--restart`. `--restart` deletes both without reading them. Every stage is
  deterministic, so a restart after a power cut gives the same bytes.

**Stages:**
- **S1** Byte-copy the 4 dataset files into `SEALED/work/` and check their shas again. out/dataset_v0 stays at the pre-held
  state and is never written.
- **S2** All ok ids = ok rows of work/candidates.jsonl ∪ work/topup.jsonl, all roles including held_out.
  Write them to SEALED/ids_1.jsonl.
- **S3** Held pass 1, in m2 with cwd /home/arjun/polyzero-m2:
  `gen_contamination.py --refs held --folders ... --programs SEALED/ids_1.jsonl --workers 14 --drop SEALED/sealed_held_drop_1.jsonl --sealed SEALED/held_sealed_1.json`.
- **S4** Loop for k = 1..40:
  1. Topup in the pinned worktree: `build_dataset_v0.py topup --out SEALED/work --judge-raster native --workers 8`,
     with `--drop` for every seen drop file and every SEALED drop file.
  2. Copy topup_programs.jsonl to SEALED/topup_k_programs.jsonl. If it has 0 rows, stop. Never call gen_contamination with
     0 programs: `np.stack([])` raises.
  3. Run `--refs seen` on it, writing `--out SEALED/seen_topup_k.json` and then SEALED/sealed_seen_drop_k.jsonl.
  4. Run `--refs held` on it, writing SEALED/sealed_held_drop_{k+1}.jsonl.
  5. If both have 0 drops, stop.
  6. If k reaches 40 without converging: FAIL.

  Drop file names must be unique, because the manifest keys drop files by file name.
- **S5** Final in the pinned worktree: `build_dataset_v0.py final --out SEALED/work` with all drop files. This writes the full
  manifest, which stays sealed.
- **S6** Checks, run inside the driver, each printing `check <name> PASS|FAIL`:
  - I1 coverage: every ok row in work/{candidates,topup}.jsonl has a seen verdict and a held verdict.
  - I2 no selected id is in any drop file, in the canaries, or matches a canary hash.
  - I3 every cell's stream is contiguous and has no repeats.
  - I4 every train cell is at quota, or its stream reached 5 x quota.
  - I5 the loop converged.
  - I6 `inputs.check_programs_manifest(release)` passes, and the release manifest's keys are in the allowlist.
  - I7 the S0 state still holds at the end.
- **S7** Release:
  - Copy programs.jsonl and canaries.jsonl to `--release`.
  - Write `--release/manifest.json` from the full manifest:
    - REMOVE `excluded_per_kind`, `shell_filter`, `shell_filter_flagged`.
    - ADD `excluded_per_family`, `shell_filter_per_family`, `seen_contamination_per_kind` (from the public seen drop files
      only), `sealed_manifest_sha256`, `sealed_files_sha256` (every file under SEALED, keyed by relative path),
      `pre_held_state_sha256`, `driver_sha256`, `contamination_code_sha256`, `pinned_commit`, `contamination_passes`,
      `seen_drop_total`, `held_drop_total`.
    - Keep everything else, including `per_kind`, `shortfall` and `nf_repairs_per_kind`. All three can be derived from
      programs.jsonl, so they add no new leak.

All subprocess stdout and stderr go to `SEALED/logs/`, which includes `topup <cell> need ...`, seen per-kind lines and
tracebacks.

**The only lines the driver may print** (a test enforces this with an allowlist of regexes):
- `stage <name> start` and `stage <name> done <s>s`;
- `heartbeat <stage> <s>s` every 300 s. The held run is silent for about 40 min, so without this the watchdog would flag a stall.
- Pass 1 only: the held run's 4 lines `generator family <f> checked <n> dropped <n>`;
- `pass <k> new_rows <n> new_ok <n> seen_drops <n> held_drops <n>` (totals only);
- `held kinds over 10%: <n>` (a count, never names);
- `check <name> PASS|FAIL`;
- `final programs <n> short_cells <n>`;
- `sha256 <relative path> <hex>` for the release files and the sealed full manifest;
- on any error, only `FAILED at <stage>: <ExceptionClass>` and exit 2. The message and traceback go to SEALED/logs only.
  RasterMismatch names a job, and that job could be a held-pass top-up seed.

## Rules for agents afterwards (into D60 and AGENTS.md)
- **May:**
  - use out/dataset_v0/final/{programs.jsonl, manifest.json, canaries.jsonl} through loaders and check tools;
  - read per-split and per-family aggregates, and the `per_kind` split counts the loaders check;
  - read out/ops/sealed_run.log, which holds allowlisted lines only;
  - run `sha256sum` on sealed files.
- **May not:**
  - open, print, grep, copy or summarise anything under out/sealed/;
  - compute, display or use the held-drop id set, or any per-kind or per-cell held count, directly or by reconstruction.
    In particular, agents may not:
    - diff or set-subtract release/programs.jsonl against candidates.jsonl, out/dataset_v0/topup.jsonl, the seen drop files
      or any seen-only selection;
    - list per-cell seed gaps or seeds beyond the public top-up range;
    - run `select`/`topup`/`final` on dataset_v0 inputs outside the driver;
    - use gap membership as a label, filter, render list or selection.
- **Residual risk, accepted and recorded:** seed gaps and per-cell counts in programs.jsonl are inherent. This covers short
  cells and the held-out kinds' cells. There is one held-out kind per family, so this is family-granular, which R7 allows.
  Only the rule protects these, which is the same protection as for targets/h1 on disk.
- **No agent opens the sealed per-kind or histogram files, the advisor included.** Only Arjun may.

## Seen >10 % kinds (pre-registered "-> advisor", ruled now)
The three kinds over 10 %:
- potion_bottle 25.9 % (623/2,409);
- cottage 24.9 % (600/2,410);
- treasure_chest 11.1 % (268/2,411; expected, about 11.8 %).

**Accept:** drop and refill as pre-registered. The D40 bar stays at .80, and no generator changes (the kinds and candidates are
frozen). cottage/medium/plain 126/185 and crystal_cluster/small/varied 433/463 stay short under the 5 x cap rule, with no
redistribution (R1). Record this in candidates_v0_result.md. The gate report marks m1v2/25_cottage and m1v2/30_potion_bottle as
dense-neighbourhood lines (report-only).

**Held >10 % (pre-registered now, before the run):** same response, drop and refill. Only the count is printed; no agent learns
the names.

## Verification (all must pass before Arjun runs it)
1. Tests: `CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONHASHSEED=0 timeout 1200 /home/arjun/polyzero/.venv/bin/python -m pytest -q tests/test_dataset_v0.py tests/test_dataset_v0_sealed.py`.
   The driver tests use stub pinned/contamination scripts and cover:
   - (a) stdout allowlist. Mutation check: echoing a stub's `topup cell ...` line must fail.
   - (b) the release key allowlist and `sealed_manifest_sha256`.
   - (c) the S0 refusals: sha, commit, dirty tree, existing dir.
   - (d) a loop with drops in passes 1 and 2 converges in 3 passes; 40 passes gives FAIL.
   - (e) I1 fails when a stub skips one id (mutation check).
   - (f) the error path prints only the class line.
   - (g) the heartbeat.
   - (h) gen_contamination is never called with 0 programs.
2. Opus reads the driver in full: PASS or FAIL.
3. Rehearsal by the senior, on a scratch copy:
   - Use `--public` = a copy of out/dataset_v0 and `--folders` = 2 fake "held" folders (families.yaml + YAML programs from
     generator seeds ≥ 3,000,000, one per family, so new drops are guaranteed). The real targets are never used.
   - Run the full program set.
   - Required: ≥ 2 loop passes, all checks PASS, stdout only allowlisted lines.
   - Afterwards, delete the scratch copy and record the wall time.
4. Commit pre_held_state.json, D60, AGENTS/.ignore, the question and this ruling. Then hand Arjun the command above.
5. After his run: check_programs_manifest on the release, then ask the advisor for the **manifest-freeze FINAL** with the
   sealed_run.log lines and the shas. No training before that ruling.
