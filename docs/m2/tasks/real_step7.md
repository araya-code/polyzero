# Task real_step7: the checked driver of the real step-7 runs (D58)
Read docs/m2/step7_registration.md (the law here; change nothing in it), scripts/ops/rehearse_step7.py, scripts/train_step7.py, train_value_step7.py,
precompute_step7.py, value_labels.py, value_precompute_step7.py, polyzero/model/ckpt.py. Write two scripts and their tests; change no other file. A bug you find in an
existing script: report file:line and a proposed fix, do not repair it.

## A. scripts/check_manifest.py --programs P --manifest M --canaries C --out OUT.json
Independent check of the frozen dataset (D58 point 11). It must NOT import build_dataset_v0 or polyzero.model.inputs: the rules are written again here from the registration.
Checks: programs sha and count against the manifest; split = the seed rule (seed % 40) for train kinds, `held_out` for exactly the held-out kinds of docs/m2/kinds_v1.yaml (seeds from
1,000,000 up); ids unique; NF hashes unique over the whole file; no canary by key or by hash; every kind x budget x preset cell: count per split, cells with no val_a / test row listed.
Optional `--sample N`: regenerate N programs chosen by hash order and compare the NF hash. Exit 0 only if all pass; prints counts only.

## B. scripts/ops/real_step7.py STAGE --root DIR
One command per stage, each refuses to start unless the earlier ones are done and their SHAs are unchanged. State in DIR/state.json (atomic writes). Reuse helpers of rehearse_step7.py by import.
Stages: `check` (A, sample 500) → `stores` (precompute, splits train,val_a given explicitly) → `parity` (nano15, 2,000 steps, fp32 and bf16, same seed; weights deleted; point 3 and r
of point 4) → `plan` (computes N, P, dtype, r, S and the three subset counts by the formulas of points 4 and 6, writes DIR/plan.json and the filled table of the registration
as DIR/registration_table.md; nothing is trained) → `policy_full` → `labels` (500-program cost forecast first, fallback of point 7) → `value_pre` → `value` →
`policy_half` → `nano10` → `nano5`; optional `policy_quarter`, `policy_eighth`.
- Every training stage refuses unless DIR/plan.json has the same SHA as the line `plan sha256:` in docs/m2/step7_registration.md at HEAD and the tree is clean: the senior commits that line.
- `--dry-run` prints the exact command lines. Each stage writes its log, wall time, exit code, SHAs of inputs and outputs. A training stage resumes with the trainer's `--resume` after an interruption.
  Hard timeout = box + 10 %; only `parity` and training stages see the GPU. Never calls stop_d.py, never names a test or held-out split.
- If a trainer cannot do what the registration says (for example how the 2,000 parity steps are cut without changing the schedule, or the id-list SHA of a subset), say it; no workaround that changes the meaning.

Tests (fake commands, no real training, < 60 s): the formulas on fixed numbers (both branches of the min, rounding down to a multiple); order and refusal on a changed SHA; refusal without the committed
plan line; fallback of the labels chosen from the forecast; parity rule at 1.0 % and just above and with NaN; every fault class of script A is caught (one test each); GPU visible only where allowed.
Run also tests/test_step7_isolation.py (add both scripts to its list: that edit is allowed). CPU only, at most 2 processes, foreground. Report: at most 25 lines.
