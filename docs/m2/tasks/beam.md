# Task beam: token-level beam decoder (9(v), the policy part of step-8 arm A) + two legality gaps

Goal: `polyzero/model/decode_v1.py` gets `beam(...)`, a token-level beam over `BrainV1.topk_tokens`, whose complete
programs are ranked by the exact verifier in `scripts/eval_step7.py`. Policy log-prob only: no value head in this task
(a later task adds it), no refine. `greedy` stays the STOP D decoder.
Read first: decode_v1.py, brain_v1.topk_tokens, legality.py, samples.program_samples, kernel/build.BuildCache,
scripts/eval_step7.py, tests/test_decode_v1.py, tests/test_legality.py.

## Part 1: two legality gaps (fix first; greedy and beam share them)
1. **No legal width bin.** legality.field_mask -> width_mask.require_legal raises ValueError when no bin fits w_max.
   Nothing masks this upstream, so `greedy` raises and the caller (eval_step7, stop_d) crashes. Fix at search time only:
   - `mask_fn_for` returns an all-False mask for that field (use width_mask.legal_bins or a narrow check; no blanket
     `except ValueError`). `field_mask` / `require_legal` keep raising for the dataset and the loss.
   - `topk_tokens` drops a partial token whose field has no legal class (never NaN log-probs), and returns `([], trunk)`
     when nothing is left. Other variants survive.
   - `greedy` then returns `(None, tokens, "mask:no_legal_token")`. `greedy_token` raises a clear ValueError on empty.
2. **Part mirror.** field_mask(..., "mirror", parent=...) implements the tier copies rule, but neither `mask_fn_for` nor
   `samples.program_samples` asks for it. Use it in both, with the already chosen / expert `parent` class in legality
   layout (root = parts_max). Check that precompute pack/unpack carries the new mask key and that the loss uses it.
   No real dataset exists yet, so changing the samples is allowed. The smoke store has no mirror masks; it must still load.

## Part 2: interface
```python
class BeamResult:   # dataclass
    finished: list  # [(logp, tokens, program)], best logp first, at most B
    dead: dict      # reason -> count
    tokens: list    # tokens + reason of the first dead candidate when nothing finished (what greedy reports)
    reason: str | None
    stats: dict     # steps, expansions (trunk calls), children_tried, deduped, max_live
def beam(model, tgt, cfg, B=8, K=16, t=None, max_tokens=600, native="scalar") -> BeamResult
```
- `native`: None -> bc=None (the reference build); "scalar" / "rust" -> one `BuildCache(cfg, prefix=True, native=native)`
  for the whole decode, passed to prefix_inputs and mask_fn_for. Numbers go to the model unchanged: batch of 1 per
  beam, no batched trunk (exactness first; speed is a later task).
- A live beam = (logp, tokens, cache, s) where `s` = its prefix_inputs, already built. Step:
  1. Expand every live beam with `topk_tokens(collate([s]), mask_fn_for(...), K)`; child logp = parent logp + token logp
     (python floats). No length normalisation.
  2. Order all children by (-logp, parent rank, child rank): deterministic.
  3. Walk them in that order until B children are live:
     - same token list as an earlier child of this step -> skip, count `deduped` (distinct classes can decode to one token);
     - END -> decode; success goes to `finished`, an exception is dead `decode:<Type>`. END does not use a live slot;
     - len(tokens) == max_tokens -> dead `max_tokens`, nothing built;
     - else prefix_inputs with a COPY of the parent's cache dict; IRError / KernelError -> dead, same reason strings as
       greedy; success -> live. A dead child never costs a slot: the walk goes on.
     An expansion with no legal token -> dead `mask:no_legal_token`.
  4. `finished` keeps the B best by logp (stable).
- Stop when no beam is live, or `finished` holds B and the best live logp <= the worst finished logp (log-probs only
  fall, so no live beam can still enter: say so in a comment).
- B=1, K=1 must equal `greedy` exactly: tokens, program, and the reason on failure (mind greedy's order of checks at
  max_tokens). Share code with greedy where that keeps one path; greedy's signature and return value do not change.

`scripts/eval_step7.py`: `--decoder greedy|beam` (default greedy), `--beam-b 8 --beam-k 16 --native scalar|rust|off`.
- `decode_score(model, name, prog, cfg)` keeps its signature, and greedy rows keep their keys and values.
- Beam: score EVERY finished program exactly as the greedy path does (reference `build(got, cfg)` without a cache,
  judge gates "fast", failure = 0; factor that into one helper used by both). Keep the best IoU (ties: higher logp).
  Build the Target once. The row gets extra keys: decoder, b, k, native, n_finished, best_rank (logp rank of the
  winner), iou_rank0 (IoU of the highest-logp program), dead, stats. Nothing finished -> iou 0, error = reason.

Do not change scripts/stop_d.py, scripts/r6_gate.py, the kernel, the judge or any bar. No new dependency.

## Tests (`tests/test_beam_v1.py`; additions to test_legality.py / test_decode_v1.py as needed). Keep the new file < 5 min on CPU.
1. B=1, K=1 == greedy on the 7 examples (tokens, reason, program): with a small model overfit as in test_decode_v1 (one
   run must FINISH a program) and with a random-initialised model (failure paths); small max_tokens (~60) except for
   the finishing run.
2. D44(11) identity on the 7: native="scalar" vs None: identical finished tokens, logps (==, no tolerance), dead counts,
   and byte-identical reference meshes of the finished programs. Plus, without a model: at every expert prefix of the 7,
   prefix_inputs and every width mask with the scalar cache equal bc=None byte for byte (one cache for the whole walk).
   Prove it is not vacuous: assert the scalar arm built ops and at least one width mask was compared.
3. Lineage cache: wrap prefix_inputs during a beam with B >= 4 and check every result equals a call with a fresh cache.
   At least two live beams must hold different committed parts at the same committed count.
4. Scripted stub model (topk_tokens returns given rows): ordering and ties, END takes no slot, dead child does not cost a
   slot, dedupe, the stop rule (and that it does not stop one step early), max_tokens, all dead -> reason.
5. Legality: a w_max too small for every bin -> greedy returns `mask:no_legal_token` instead of raising, and with K > 1
   other tokens survive; a mirror class over the tier is masked in mask_fn_for and in program_samples; the
   search == training mask test covers mirror.
6. eval_step7 beam row: best-of-finished is picked by IoU, not logp (stub or monkeypatched decoder).
Mutation-check and report each: share the cache dict between children -> 3 fails; drop the mirror mask -> 5 fails; a dead
child uses a slot -> 4 fails; stop one step early -> 4 fails. Restore the code after each.

## Smoke (report the numbers; run one at a time)
`scripts/eval_step7.py --ckpt /home/arjun/polyzero-m2/out/step7/smoke/run1/best.pt --set seven --threads 4` with (a) greedy,
(b) --decoder beam --beam-b 1 --beam-k 1, (c) --decoder beam --beam-b 4 --beam-k 8, (d) as (c) with --native off. Write to
out/beam_smoke_{a,b,c,d}.jsonl. Report per run: mean IoU, zeros, zero reasons, seconds per program. (a) == (b) and
(c) == (d) must hold on every field except seconds and the decoder / native labels. The checkpoint is a 100-step smoke
model: low IoU is expected. If (c) exceeds 20 min, use --beam-b 2 --beam-k 4 and say so.

Done when: both parts, the tests, the mutation checks and the smoke are done and in .task_report.md, and the Check passes.
Check: /home/arjun/polyzero/.venv/bin/python -m pytest -q -W ignore tests/test_beam_v1.py tests/test_decode_v1.py tests/test_legality.py tests/test_brain_v1.py tests/test_step7_isolation.py
