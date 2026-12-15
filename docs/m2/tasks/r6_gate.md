# Task r6_gate: R6 regression gate script (step 7)

Goal: `scripts/r6_gate.py` decides whether a candidate checkpoint regresses against the incumbent (D53 R6).

Interface:
`python scripts/r6_gate.py --incumbent A.pt --candidate B.pt --store STORE --out OUT.json [--val-split val_a]
 [--val-limit 0] [--a512-limit 512] [--threads 4] [--skip-a512]`
- For EACH checkpoint compute: (1) val NLL = `evaluate(...)` from scripts/train_step7.py on `load(store, val_split,
  val_limit)` (reuse those functions by import, do not copy them); (2) mean Fast IoU on the 7 examples and (3) mean Fast
  IoU on val_a512, both via `decode_score` / `val_a512` from scripts/eval_step7.py (same failure = 0 rule). Load
  weights with `polyzero.model.brain_v1.load_weights`, as eval_step7 does.
- Pure function `verdict(inc: dict, cand: dict) -> (ok: bool, reasons: list[str])` with keys nll, iou_seven, iou_a512:
  FAIL if cand.nll > inc.nll * 1.01, or cand.iou_seven < inc.iou_seven - 0.005, or cand.iou_a512 < inc.iou_a512 - 0.005
  (a skipped metric is None on both sides and is not compared). Exactly at the boundary = PASS.
- OUT.json: both metric dicts, verdict, reasons, provenance (`polyzero.model.provenance.provenance(incumbent=...,
  candidate=..., store_meta=...)`). Print one JSON line summary. Exit 0 on PASS, 6 on FAIL.
- Never reads test, val_b or held_out splits (refuse them in --val-split); never opens targets/h1 or targets/h2.

Tests: `tests/test_r6_gate.py`: verdict boundaries (exact 1 % NLL = PASS, just over = FAIL; IoU exactly -0.005 = PASS,
just under = FAIL; None skipped); --val-split test/val_b/held_out refused. Add r6_gate.py to the SCRIPTS list in
tests/test_step7_isolation.py.

Smoke (report the output): incumbent /tmp/claude-1000/s/971412359155/scratchpad/run1/best.pt, candidate
/tmp/claude-1000/s/971412359155/scratchpad/run4/best.pt, store /tmp/claude-1000/s/971412359155/scratchpad/pre,
--val-split train --val-limit 3 --skip-a512 --threads 1 --out out/r6_smoke.json (exit 0 or 6 are both fine).

Done when: the script, the tests and the isolation-list change exist, the Check passes, the smoke ran.
Check: /home/arjun/polyzero/.venv/bin/python -m pytest -q -W ignore tests/test_r6_gate.py tests/test_step7_isolation.py
