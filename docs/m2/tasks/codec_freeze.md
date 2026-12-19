# Task codec_freeze (Codex sol HIGH: codec code). Advisor FINAL ruling docs/m2/advice/20261220_0005_codec_freeze_roles.md

Base: wip/m2 at the commit that adds this file. D54 result: W256 (docs/m2/step6/codec_bakeoff_run3.json).
## 1. Table (docs/m2/actions_v1_fields.yaml)
- `version: 1`, `frozen: true`; remove the DRAFT header lines (keep the head-kind / quantiser documentation).
- `quant.size.range: [0.0009, 1.0]`; bins 256, translate and pose_frame world stay.
- `ARRAY.angle.classes: [20.0, 22.5, 24.0, 51.4286, 60.0, 65.4545, 90.0, 240.0, 270.0, 360.0]` (check the exact float values the
  generators emit, e.g. 360/7 rounded as the IR stores it; scripts/ops/angle_check_d59.py is the advisor's check).
- `roles: [other, <the 47 sorted>]` (`other` index 0). The 47 = roles in >= 3 of the 48 train kinds (docs/m2/kinds_v1.yaml
  train lists) over budgets x 3 presets x seeds 0-2, top LEVEL: antenna arm axle band barrel base body brace canopy cap collar
  crossbar door engine fin finial flange foliage foot frame fruit glow handle hub hull leg lens moss mound mount plinth pole
  post rail rib rim rock roof sensor stem thruster tower trunk vent wall wheel window. Write the measurement as
  scripts/role_vocab.py (prints and writes docs/m2/step6/role_vocab.json: kinds, seeds, counts per role, kinds per role,
  share of parts that map to `other`); the table list must equal its output.
- `ring_max: null` stays, with a comment that none was measured.
## 2. default.yaml
`model.actions_v1: {table: docs/m2/actions_v1_fields.yaml, table_sha256: <sha>}` (no numbers copied). `fields.table()` on the
default path refuses a sha mismatch.
## 3. Roles plumbing
- New `polyzero/model/roles.py`: blueprint role by exact string match against the frozen list, else `other`; assert the
  blueprint part names equal the program's part names. A helper that regenerates the blueprint from (kind, budget, preset,
  seed) for dataset rows.
- `actions.encode(..., roles=None)`: None = every part `other`, byte-identical tokens to commit d0ef2e9 (test it on the 45 + 7
  and a generator sample).
- `expert_tokens` / `program_samples` carry roles across the re-encode; scripts/precompute_step7.py passes them in.
- scripts/value_labels.py: prefixes carry the expert's roles; PART siblings inherit the expert's role; role never perturbed.
- The 45 + 7 map to `other`.
## 4. build_dataset_v0 codec check (_check_frozen_codec)
- `unflatten(flatten(t)) == t`, else `codec:table`; every bins field |residual| <= 0.5 step + 1e-9, else `codec:residual`.
- Both mutation-tested (the old angle table; a size below the floor).
## 5. Freeze evidence
- `tests/test_codec_freeze.py` recomputes the sha256 of: fields.yaml, actions.py, fields.py, legality.py, normal_form.py,
  width_mask.py, samples.py, roles.py, kernel/width_nf.py, the canonical JSON of `model.actions_v1`, scripts/role_vocab.py and
  docs/m2/step6/role_vocab.json, against docs/m2/codec_freeze_v1.json (write it).
- Table run (write scripts/ops/codec_table_run.py, up to 14 workers): flatten + unflatten + residual check with the frozen
  table on the 3,082 bake-off pool (same sources as scripts/codec_bakeoff.py) plus gazebo and stone_gateway, all budgets x
  presets x seeds 0-199. Must give 0 failures; write the counts to docs/m2/step6/codec_table_run.json.
## 6. Tests to run and report
fields, actions, normal_form, samples, decode_v1, legality, width_mask, value_labels, value_data, precompute_step7,
dataset_v0, test_codec_freeze (GPU hidden, timeout 1200 each file group).
## Rules
AGENTS.md hard rules. Never open targets/h1 or targets/h2. No commit/merge/push/stash. Do NOT write DECISIONS.md (the senior
writes the D59 row from your codec_freeze_v1.json). Report (last message <= 30 lines): changes per file, the table run
counts, the role share of `other`, tests and results, anything you could not do.

## Amendment (advisor FINAL, 20 Dec ~00:40, after sol's preflight: exact float equality cannot hold)
Replaces the `unflatten(flatten(t)) == t` check in section 4. `codec:table` is raised when, per token, after the caller has
restored BEGIN (D, palette, budget must come back unchanged):
- `flatten` raises; or the token-type sequence differs, or a token's key set differs;
- any cat, pointer, sign, present or bin index differs (exact);
- any residual differs by more than 1e-9 step (in step units);
- `canonical(decode(unflatten(flatten(t)))) != canonical(decode(t))` (byte-equal canonical IR; no second build/Judge pass).
Run it on both `tokens` and `dec_tokens`, as the current check does. The `codec:residual` check (|residual| <= 0.5 step + 1e-9)
stays. Mutation tests, each failing on the old code: the old [360.0] angle table -> codec:table; a residual changed by 1e-6
step -> codec:table; a 1-ulp change -> no codec:table. (The rule follows tests/test_fields.py `_restore` + `_close`.)
