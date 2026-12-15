# Task identity_9v: the 9(v) identity script (step-7 review change 15). MAY START NOW (`beam` is merged).

Until `beam_value` is merged, `decode_v1.beam` has no `value_weight` and no V / score. So: `--value-weight` defaults to 0 and is
passed on only when it is non-zero; compare logp always, and V / score only when the finished rows carry them; a non-zero
weight with a beam that does not take it -> a clear error. Do not edit decode_v1.py, brain_v1.py or the kernel (other
workers have them).


Goal: `scripts/identity_9v.py` proves, at the first usable checkpoint, that the search kernel (scalar arm) and the
reference kernel give the same policy-builder outputs. PASS is required before any step-8 run; FAIL -> trunk nano5.

Interface: `python scripts/identity_9v.py --ckpt RUN/best.pt --out OUTDIR [--set m1v2|seven] [--limit 0] [--b 8] [--k 16]
 [--value-weight W] [--threads 4] [--eval-rows FILE.jsonl --eval-m1v2 FILE.jsonl]`
- `m1v2` = the 45 (targets/m1v2; this script is the only step-7 script besides stop_d that may read them), `seven` =
  examples/. Never targets/h1 or targets/h2.
- Usable-checkpoint check (pre-registered), reported first: greedy decodes build on >= 40/45 and val-A Fast IoU >= .5
  (from the given eval rows, which must carry the same ckpt_sha256). Not usable -> verdict NOT_USABLE, exit 5, unless
  `--smoke` (then the verdict is prefixed SMOKE and never counts).
- Per program: greedy and beam, each with native=None and native="scalar", in one process with the same thread count.
  Compare without tolerance: token lists, logp / V / score floats (==), dead counts, finished order, and the finished
  programs' meshes built by each arm (vertex and face bytes). Row: {name, decoder, equal, first difference (field, index),
  n_finished, ops built by the scalar arm, numpy fallbacks counted}.
- Not vacuous: the summary has the total number of scalar-arm ops and fallbacks; zero scalar ops -> FAIL.
- OUTDIR must not exist (one run per directory). rows.jsonl + summary.json {verdict PASS|FAIL|NOT_USABLE, counts,
  provenance}; clean tree required (provenance.require_clean) unless --smoke. Exit 0 PASS, 6 FAIL, 5 NOT_USABLE.
Tests (tests/test_identity_9v.py): a planted difference (monkeypatch one arm to move one vertex by 1 ulp) -> FAIL with the
right first difference; zero scalar ops -> FAIL; NOT_USABLE path; ckpt sha mismatch in the eval rows refused. Add the
script to SCRIPTS in tests/test_step7_isolation.py.
Smoke: --smoke --set seven --b 2 --k 4 on /home/arjun/polyzero-m2/out/step7/smoke/run1/best.pt; report the summary.
Check: /home/arjun/polyzero/.venv/bin/python -m pytest -q -W ignore tests/test_identity_9v.py tests/test_step7_isolation.py
