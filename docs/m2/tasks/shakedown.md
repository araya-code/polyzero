# Task shakedown: step-7 training shakedown script

Goal: `scripts/shakedown_step7.py` measures, before the real step-7 runs, (1) training throughput per preset and
(2) bf16-vs-fp32 loss parity, and writes one JSON. It measures only; it never trains a checkpoint that is kept.

Interface: `python scripts/shakedown_step7.py --store STORE --out OUT.json [--presets nano5,nano10,nano15]
 [--batch 64] [--steps 20] [--warmup 3] [--threads 4] [--split train] [--device cpu]`
- Build the model exactly as scripts/train_step7.py does (import its `load`, `batches`, `to`, `param_groups`, and the
  model constructor it uses; do not copy code). torch.set_num_threads(threads).
- Throughput: per preset, `steps` optimizer steps (forward + loss + backward + AdamW step) on batches from
  `load(store, split)`, the first `warmup` steps not timed; report samples/s, ms/step mean and p95, parameter count.
- Parity: per preset, with one fixed seed and the same first batch of up to 64 samples and identical initial weights,
  the loss in fp32 and under `torch.autocast(device, dtype=torch.bfloat16)` (as train_step7.evaluate does), no
  optimizer step; report both losses and the relative difference. Report only: no threshold, no pass/fail.
- OUT.json: per preset {params, samples_s, ms_step_mean, ms_step_p95, loss_fp32, loss_bf16, rel_diff}, plus
  provenance (`polyzero.model.provenance.provenance(store_meta=STORE/precompute_meta.json)`), threads, device, batch.
- Refuse --split test, val_b, held_out. Never open targets/h1 or targets/h2.
- Do NOT edit tests/test_step7_isolation.py (another task edits it; the senior adds this script there at merge).

Tests: `tests/test_shakedown_step7.py`: run main() on the smoke store with --presets nano5 --steps 2 --warmup 1
--batch 8 --threads 1 into a tmp path; check the JSON keys, samples_s > 0, rel_diff finite; refused splits exit
non-zero.

Smoke (report the output): --store /home/arjun/polyzero-m2/out/step7/smoke/pre --presets nano5,nano10,nano15
--steps 10 --warmup 2 --batch 32 --threads 2 --out out/shakedown_smoke.json

Done when: script + test exist, the Check passes, the smoke ran and its numbers are in your report.
Check: /home/arjun/polyzero/.venv/bin/python -m pytest -q -W ignore tests/test_shakedown_step7.py

Note (15 Dec): scripts/shakedown_step7.py exists from a partial attempt by Sol (stopped before test + smoke). Review it,
keep what is good, fix what is wrong, then finish the test, the smoke and the report.

## Review notes (Claude Opus, 15 Dec 20:25): finish this, same worktree
The script and test by Hydrogen are good (Check passes), but the smoke and the report are missing, and the numbers cannot
yet fix S (samples per run) because the trainer does more than the timed part. Change:
1. Time the trainer's real step: also `collate` + `to(device)` and `clip_grad_norm_(..., 1.0)`. Report per preset and dtype
   `samples_s` (the whole step, data included), `samples_s_compute` (forward .. optimizer step), ms_step_mean,
   ms_step_p95 (whole step).
2. Measure throughput in fp32 and under bf16 autocast (loss inside autocast, backward outside, as train_step7 does), from
   the same initial weights and batch order: {"fp32": {...}, "bf16": {...}}. Add `--dtypes fp32,bf16`.
3. On cuda report peak_memory_mb per preset and dtype (reset before each); on cpu null.
4. Guard against drift: say in the docstring that the timed step mirrors train_step7.main's loop.
5. Update the test to the new keys, run the smoke of the spec, and write .task_report.md with its numbers.
The 2k-step bf16 parity run (review Q5 (ii)) is train_step7 itself, run twice; it is not part of this script.
