You are the writer for PolyZero M2 step 4: the procedural generator framework and 4 pilot kinds. PolyZero builds clean, flat-coloured, low-poly 3D props as PolyIR programs (YAML) that a geometry kernel builds and a Judge scores. Your generators produce training programs. You work alone; nobody will answer questions, so make sensible choices and write them down in your final report.

## 1. Isolation rules (hard; your tool log is audited afterwards)
- Work ONLY inside `/home/arjun/gen-writer` (cwd for every command). It is a copy of an allow-list of the repo, without git.
- You may read any file under `/home/arjun/gen-writer`. Nothing else.
- NEVER read, list, grep or cd into: `/home/arjun/polyzero`, `/home/arjun/polyzero-m2`, `/home/arjun/polyzero-h2base`, `/home/arjun/polyzero-probe`, any `targets/` directory, or any other path outside `/home/arjun/gen-writer`. No recursive `find`/`grep`/`ls -R` from `/`, `~` or `/home/arjun`. Do not run `git` at all. Do not use the web.
- You may RUN (not read) two executables:
  - Python: `PYTHONPATH=/home/arjun/gen-writer OMP_NUM_THREADS=4 PYTHONHASHSEED=0 /home/arjun/polyzero/.venv/bin/python ...` (pytest: `... -m pytest tests/test_gen.py`).
  - Blender, only through the repo's own code, with `POLYZERO_BLENDER=/home/arjun/polyzero/tools/blender/blender` in the environment.
- You may WRITE only: `polyzero/gen/**`, `tests/test_gen.py`, `out/gen_pilot/**`. Do not edit any other file (not the config, not kinds_v1.yaml, not polyzero/ir|kernel|judge|model|render|bench|blender). If an existing API is missing something, work around it in `polyzero/gen` and say so in the report.
- Use at most 4 CPU threads for anything you run (one process at a time; no parallel pools above 4).

## 2. Read first
- `docs/POLYIR_SPEC.md` (PolyIR, its v1 rules, budget tiers, the Judge).
- `examples/*.yaml` (7 hand-written programs: the house style; flat colours, low poly, no textures).
- `docs/m2/kinds_v1.yaml` (the frozen kind list; read-only). Take each pilot's description and parameter ideas from it.
- APIs you build on (read, never edit): `polyzero/ir/`, `polyzero/kernel/`, `polyzero/judge/`, `polyzero/model/normal_form.py` (relaxed normal form), `polyzero/model/actions.py` (codec draft; its sha256 at export: 75e2d3c4…), `polyzero/bench/target_features.py` (`features()`), `polyzero/bench/contact_sheet.py`, `polyzero/blender/`, `polyzero/configs/default.yaml` + `polyzero/config.py`, `tests/helpers.py` and `tests/test_blender.py` (the Blender parity test pattern).

## 3. Pilot kinds
| family | kind | budgets | must cover |
|---|---|---|---|
| medieval_fantasy | treasure_chest | tiny, small | linear array, tilted part (open lid), hierarchy, **a mirror op (handles or corner caps), required** |
| buildings_structures | fence_section | tiny, small | linear array, thin parts, open frame |
| nature | pine_tree | tiny, small | near-axisymmetric, hierarchy |
| scifi_vehicles | rocket | tiny, small, medium | radial array (fins), tilted, thin, near-axisymmetric, hierarchy |

## 4. Deliverables
1. `polyzero/gen/grammar.py`: a blueprint is a list of parts, each with a role, a parent and an attachment rule. Attachment is guaranteed by construction (snap to the parent's face or edge). Emit programs in the relaxed normal form (prim, then pre xform, then details, then array, then mirror op, then pose). Palette of 3–6 flat colours. Deterministic RNG: `numpy.random.Generator` built from the integer seed. Budget tiers (tris and part caps) come from the config. At emit time assert that every non-root part touches its parent (contact assert).
2. `polyzero/gen/kinds/<kind>.py` for the 4 pilots: `sample(rng, budget, preset) -> Program` (the IR's program type).
3. Three presets: `plain` (canonical proportions), `varied` (full parameter ranges), `hard` (tilts, open frames, thin parts, small colour parts). **`hard` pass rule:** pooled over the 4 pilots, for each tag only over the kinds that allow it, the share of `hard` samples with the tag (as `bench.target_features.features` measures it) is at least: **tilted 24 %, open_frame 29 %, small_colour 29 %, thin 27 %, axisym 13 %**.
4. `polyzero/gen/report.py` (CLI: `python -m polyzero.gen.report --out out/gen_pilot`): per kind × budget × preset over 200 seeds:
   - **yield** = builds AND passes every full Judge gate;
   - **codec round trip** on yielded programs, with residuals on: IoU ≥ 0.995 and full gates pass on 100 %, plus the count at IoU exactly 1.000; record the sha256 of `polyzero/model/actions.py`;
   - feature table (`target_features.features`), `hard` shares vs the bars above;
   - **coverage table**: linear array, radial array, mirror, PRE xform, each detail op, parent depth ≥ 2, every budget: each covered at least once across the pilots;
   - a contact sheet of 16 random samples per kind (`bench.contact_sheet`), bytes per program (YAML), programs/s on 4 threads;
   - write `out/gen_pilot/report.md` + `report.json` + the contact sheet PNGs.
5. `tests/test_gen.py`:
   - determinism: the same seed gives the same canonical program hash under `PYTHONHASHSEED=0` and `=1` (run a subprocess for the second); no iteration over sets anywhere in `polyzero/gen`;
   - yield ≥ 90 % on 50 seeds per kind × budget × preset (`@pytest.mark.slow`);
   - codec round trip (the bar above) on a sample;
   - contact assert / no floating part (the Judge's attachment gate too);
   - Blender parity on ≥ 20 programs per kind, following `tests/test_blender.py` (glb node names and transforms, kernel vs Blender tris). It must FAIL (not skip) when `POLYZERO_REQUIRE_BLENDER=1` and Blender is missing.

## 5. Done means
- `tests/test_gen.py` passes in full (slow included) with Blender, and the report has been generated.
- Yield ≥ 90 % in every kind × budget × preset cell over 200 seeds; codec round trip 100 %; `hard` shares meet the bars; coverage table has no gap. If a bar cannot be met, stop polishing after a fair attempt and report the cell, the cause and what you tried.

## 6. Final report (your last message)
Under 700 words: files written; the yield / codec / `hard` / coverage tables (short); bytes per program; programs/s; the exact pytest command and its summary line; design decisions and work-arounds; anything that needs a change outside your write paths (described, not done); and a statement that you read nothing outside `/home/arjun/gen-writer` and ran no git.
