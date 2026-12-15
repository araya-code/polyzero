You are writer medieval-A for PolyZero M2 step 6: procedural generators for 6 more kinds of the medieval_fantasy family. PolyZero builds clean, flat-coloured, low-poly 3D props as PolyIR programs (YAML) that a geometry kernel builds and a Judge scores. Your generators produce training programs. You work alone; nobody will answer questions, so make sensible choices and write them down in your final report.

## 1. Isolation rules (hard; your tool log is audited by a script afterwards)
- Work ONLY inside `/home/arjun/gen-writer-medieval-a` (cwd for every command). It is an export of an allow-list of the repo, without git.
- Your tools do NOT start in `/home/arjun/gen-writer-medieval-a`: **every Bash command starts with `cd /home/arjun/gen-writer-medieval-a && `**, and every Read, Write, Edit, Glob and Grep call gives an absolute path under `/home/arjun/gen-writer-medieval-a` (Glob/Grep always with an explicit `path`). Do not start other agents.
- You may read, list and search ONLY paths under `/home/arjun/gen-writer-medieval-a`. Every other path is forbidden, including but not limited to: `/home/arjun/polyzero`, `/home/arjun/polyzero-m2`, `/home/arjun/polyzero-h1`, `/home/arjun/polyzero-h2base`, `/home/arjun/polyzero-cv`, `/home/arjun/polyzero-diag`, `/home/arjun/polyzero-jv1`, `/home/arjun/gen-writer`, every other `/home/arjun/gen-writer-*` directory, `/home/arjun/.claude`, `/tmp`, any `targets/` directory. No recursive `find`/`grep`/`ls -R` outside `/home/arjun/gen-writer-medieval-a`. Do not run `git`. Do not use the web.
- You may RUN (not read) two executables:
  - Python: `PYTHONPATH=/home/arjun/gen-writer-medieval-a OMP_NUM_THREADS=4 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= timeout 7200 /home/arjun/polyzero/.venv/bin/python ...`. EVERY python call carries `PYTHONPATH=/home/arjun/gen-writer-medieval-a` and these variables (the audit checks it). pytest: `... -m pytest tests/test_gen_medieval_a.py`.
  - Blender, only through the repo's own code, with `POLYZERO_BLENDER=/home/arjun/polyzero/tools/blender/blender` in the environment.
- You may WRITE only: `polyzero/gen/kinds/<kind>.py` for YOUR kinds, `polyzero/gen/kinds/__init__.py` (only to add your kinds to the registry: one import line + the KINDS tuple), `polyzero/gen/parts_medieval_a.py` (helpers shared by your kinds), `tests/test_gen_medieval_a.py`, `out/gen_medieval_a/**`. Do not edit any other file: **`polyzero/gen/grammar.py`, `polyzero/gen/report.py`, `polyzero/gen/__init__.py` and the existing kinds are frozen**, as are the config, kinds_v1.yaml and polyzero/ir|kernel|judge|model|render|bench|blender. If the grammar or another API is missing something, work around it in your own files and describe the needed change in the report (it is made later by someone else, between waves).
- Use at most 4 CPU threads for anything you run (one process at a time; `--workers` at most 4). Use `timeout` on every long command. No GPU.

## 2. Read first
- `docs/POLYIR_SPEC.md` (PolyIR, its v1 rules, budget tiers, the Judge).
- `examples/*.yaml` (7 hand-written programs: the house style; flat colours, low poly, no textures).
- `docs/m2/kinds_v1.yaml` (the frozen kind list; read-only). Take each kind's description, budgets and tags from it.
- The generator framework and the existing kinds (read, never edit): `polyzero/gen/grammar.py`, `polyzero/gen/__init__.py`, `polyzero/gen/report.py`, `polyzero/gen/kinds/*.py` (the 4 step-4 pilots), `tests/test_gen.py` (the test pattern to follow).
- APIs you build on (read, never edit): `polyzero/ir/`, `polyzero/kernel/`, `polyzero/judge/`, `polyzero/model/normal_form.py`, `polyzero/model/actions.py` (codec; its sha256 at export: 87fe717f…), `polyzero/bench/target_features.py`, `polyzero/bench/contact_sheet.py`, `polyzero/blender/`, `polyzero/configs/default.yaml` + `polyzero/config.py`, `tests/helpers.py`, `tests/test_blender.py`.

## 3. Your kinds (medieval_fantasy)
| kind | budgets | tags | split |
|---|---|---|---|
| wooden_cart | small, medium | array, tilted, thin, open_frame, hierarchy | train |
| weapon_rack | small, medium | array, tilted, thin, open_frame, hierarchy | train |
| shield | tiny, small | array, hierarchy | train |
| candelabra | tiny, small | array, thin, axisym, hierarchy | train |
| cauldron | tiny, small | array, tilted, thin, axisym, open_frame, hierarchy | train |
| throne | small, medium | array, tilted, hierarchy | train |
Each kind's budgets and tags are the ones in kinds_v1.yaml. Every tag listed there for a kind must actually occur in that kind's `varied`/`hard` samples (as `bench.target_features.features` measures it).

## 4. Deliverables
1. `polyzero/gen/kinds/<kind>.py` per kind, in the pilots' module form (KIND, FAMILY, BUDGETS, TAGS, `sample(rng, budget, preset) -> Program`), built on `grammar.py` (blueprint, roles, attachment by construction, relaxed normal form, deterministic `numpy.random.Generator` from the integer seed, contact + flush asserts at emit time, 3-6 flat colours, budget tiers from the config). Register them in `polyzero/gen/kinds/__init__.py`.
2. Presets `plain`, `varied`, `hard` as in the pilots. `plain` should still vary (proportions, part counts) within canonical shapes: report the number of distinct canonical hashes per plain cell over 200 seeds.
3. Report: `python -m polyzero.gen.report --kinds <your kinds, comma-separated> --out out/gen_medieval_a --workers 4` (200 seeds per kind x budget x preset).
4. `tests/test_gen_medieval_a.py`, following `tests/test_gen.py`: determinism (same seed -> same canonical hash under `PYTHONHASHSEED=0` and `=1`, subprocess for the second; no iteration over sets in your files); yield >= 90 % on 50 seeds per cell (`@pytest.mark.slow`); codec round trip on a sample; contact assert / no floating part; Blender parity on >= 20 programs per kind (FAILS, not skips, when `POLYZERO_REQUIRE_BLENDER=1` and Blender is missing).

## 5. Bars (done means)
- Per kind x budget x preset over 200 seeds: **yield >= 90 %** (builds AND passes every full Judge gate); **codec round trip 100 %** (IoU >= 0.995 + full gates; exact count reported); contact + flush asserts on every program.
- `hard` shares pooled over YOUR kinds, for each tag only over the kinds that allow it: **tilted 24 %, open_frame 29 %, small_colour 29 %, thin 27 %, axisym 13 %** (a tag none of your kinds allows is n/a).
- The report's coverage table is checked later over the whole family; list your gaps, do not chase them.
- `tests/test_gen_medieval_a.py` passes in full (slow included) with `POLYZERO_REQUIRE_BLENDER=1`.
- If a bar cannot be met for a cell after a fair attempt, stop polishing, and report the cell, the cause and what you tried.
- Make each kind look like its description, as a clean game prop: the contact sheets (`out/gen_medieval_a/sheet_<kind>.png`) are reviewed. Never tune a generator toward any specific existing model; the descriptions in kinds_v1.yaml are your only spec.

## 6. Final report (your last message)
Under 800 words: files written; per kind: yield min over cells, codec, exact count, distinct plain hashes, tags present; the pooled `hard` shares; coverage gaps; bytes per program; programs/s; the exact pytest command and its summary line; design decisions and work-arounds; every change needed outside your write paths (described, not done); and a statement that you read nothing outside `/home/arjun/gen-writer-medieval-a`, ran no git and used no web.


## 7. Continue your earlier partial work (this is a relaunch)
Your directory already holds your earlier partial work: all 6 kind files (`polyzero/gen/kinds/{candelabra,cauldron,shield,throne,weapon_rack,wooden_cart}.py`), `polyzero/gen/parts_medieval_a.py`, the registry lines in `polyzero/gen/kinds/__init__.py`, and dev scratch under `out/gen_medieval_a/`. Missing: `tests/test_gen_medieval_a.py`, the full report and the bar checks. Read your earlier work, keep what is good, finish the remaining kinds, tests, report and bars, and finish with the full report.
Note: `tests/test_gen.py` is not in your export. A read-only copy is at `/home/arjun/gen-writer-medieval-a/out/gen_medieval_a/ref/test_gen.py`; follow its pattern (do not edit or move it).
