# M2 step 4 — generator framework + 4 pilot kinds: writer brief v2 (14 Dec; advisor APPROVE WITH CHANGES ~12:45, changes 1–10 applied)

Per the M2 plan (step 4, D45 R7) the code is written by a **fresh subagent** that has not seen the eval sets. Main Claude reviews only for bugs and the STOP B checks (change 10), then the advisor runs STOP B. Section "Writer prompt" below is the writer's whole context.

## Preconditions (met)
- H2 baseline finished and recorded, aggregates only (docs/m2/h2_baseline, 898eb7d).
- Advisor approved this brief with changes (applied below).

## Isolation (changes 1–3, 9)
- The writer works in **`/home/arjun/gen-writer`**, an export made by `scripts/gen_writer_export.sh` from wip/m2 with `git archive` of the allowed paths only. It has **no `.git`**, so `git show` cannot reach h2-freeze, other branches or commit messages.
- **Allow-list (anything not listed is forbidden):**
  - `docs/POLYIR_SPEC.md` (IMPLEMENTATION.md §2–4: PolyIR, v1 rules, budget tiers, Judge);
  - `docs/m2/kinds_v1.yaml` (frozen, sha256 91dd7bcd…; read-only);
  - `examples/*.yaml` (the 7);
  - `polyzero/` with `bench/` cut down to `__init__`, `target_features`, `contact_sheet`, `refine_examples`; `configs/default.yaml` with `features.quotas_h2` removed and one comment that names a prop of the 45 trimmed;
  - `tests/helpers.py`, `tests/test_blender.py`, `pyproject.toml`.
- **Forbidden explicitly:** `/home/arjun/polyzero`, `/home/arjun/polyzero-m2`, `/home/arjun/polyzero-h2base`, `/home/arjun/polyzero-probe` (except running the two executables below), any `targets/`, any `out/` other than the export's `out/gen_pilot/`, `docs/` other than the two files above, recursive `find`/`grep`/`ls -R` from `/`, `~` or `/home/arjun`, and `git` anywhere.
- **Executables it may run (not read):** `/home/arjun/polyzero/.venv/bin/python` (with `PYTHONPATH=/home/arjun/gen-writer`, cwd the export), and Blender through `POLYZERO_BLENDER=/home/arjun/polyzero/tools/blender/blender`.
- **Writes only to:** `polyzero/gen/**`, `tests/test_gen.py`, `out/gen_pilot/`. No config edits; no edits to any other file of the export.
- **Audit:** the writer's tool-call transcript is kept. At STOP B main Claude greps it for the forbidden patterns (`targets/`, `polyzero-m2`, `polyzero-h2base`, `/home/arjun/polyzero/` other than the two executables, `git `, `find /`, `grep -r` with a root outside the export) and shows the counts. The copy-back (`rsync` of the three write paths only into wip/m2) is a separate step by main Claude.

## Pilot kinds (Q1: approved)
| family | kind | budgets | tags covered |
|---|---|---|---|
| medieval_fantasy | treasure_chest | tiny, small | linear array, tilted (lid), hierarchy, **mirror (handles or corner caps; required, change 5)** |
| buildings_structures | fence_section | tiny, small | linear array, thin, open_frame |
| nature | pine_tree | tiny, small | axisym, hierarchy |
| scifi_vehicles | rocket | tiny, small, medium | radial array (fins), tilted, thin, axisym, hierarchy |

## Presets (Q2: approved with change 4)
- `plain`: canonical proportions.
- `varied`: full parameter ranges.
- `hard`: tilts, open frames, thin parts and small colour parts. **Pass rule:** pooled over the 4 pilots, for each tag only over the kinds that allow it, the share of `hard` samples with the tag is at least the 45's share. The 45's shares (all tiers, `bench.target_features`, computed by main Claude 14 Dec; numbers only): **tilted 11/45 = 24 %, open_frame 13/45 = 29 %, small_colour 13/45 = 29 %, thin 12/45 = 27 %, axisym 6/45 = 13 %**; box+cyl 72 % of prims; parts mean 5.5; tris mean 208.

## Definitions (changes 6–8)
- **Yield** = builds + passes every full Judge gate (the plan's definition). Over N = 200 seeds per kind × budget × preset in the report; ≥ 90 % on 50 seeds in the (slow-marked) test.
- **Codec round trip** is a separate bar: with residuals on, IoU ≥ 0.995 and the full gates pass on **100 %** of yielded programs, against `polyzero/model/actions.py` as exported (sha256 recorded in the report). The count at IoU exactly 1.000 is reported.
- **Determinism:** the same seed gives the same canonical program hash under `PYTHONHASHSEED=0` **and** `PYTHONHASHSEED=1` (D44(11) lesson). No iteration over sets or dict views of sets anywhere in `polyzero/gen`.
- **No part floats** = the Judge's attachment gate passes **and** a grammar-level contact assert at emit time (every non-root part touches its parent by construction).
- **Blender parity** on ≥ 20 programs per kind is required at STOP B (not skipped when Blender is missing: the test fails, not skips, under `POLYZERO_REQUIRE_BLENDER=1`).

## Deliverables
1. `polyzero/gen/grammar.py`: blueprint = list of parts with role, parent, attachment rule; attachment by construction; emits the relaxed normal form (prim, pre xform, details, array, mirror op, pose); palette of 3–6 flat colours; deterministic RNG (`numpy.random.Generator` from the seed); budget tiers (tris and part caps) from config.
2. `polyzero/gen/kinds/<kind>.py` for the 4 pilots: `sample(rng, budget, preset) -> Program`.
3. The 3 presets above.
4. `polyzero/gen/report.py`: per kind × budget × preset: yield over 200 seeds, codec round-trip counts, feature table (`bench.target_features.features`), **coverage table** (linear array, radial array, mirror, PRE xform, each detail op, parent depth ≥ 2, every budget: each covered at least once), `hard` shares vs the numbers above, a contact sheet of 16 random samples per kind (`bench.contact_sheet`), bytes per program, programs/s on 4 threads. Output under `out/gen_pilot/`.
5. `tests/test_gen.py`: determinism (both hash seeds), yield ≥ 90 % on 50 seeds (`@pytest.mark.slow`), codec round trip, contact assert, Blender parity ≥ 20 per kind (the test_blender pattern).

## STOP B (advisor): checks to show
Yield table; codec round-trip table; Blender parity ≥ 20 per kind; contact sheets; feature table and `hard` shares vs the 45; coverage table; bytes per program; programs/s (CPU-4); determinism under both hash seeds; the audit grep counts; the copy-back diff (only the three write paths).

## Main Claude's review limit (change 10)
Main Claude saw per-prop H2 information while H2 was being assembled (advisor), so its feedback to the writer is limited to **bugs and the STOP B checks**; no proportion, shape or style suggestions.

## Writer prompt
The text sent to the writer is in `docs/m2/step4_writer_prompt.md` (made from this brief; isolation rules first).
