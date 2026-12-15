# Task train_speed: batched open-part GRU + fp32 loss in step-7 training. START ONLY AFTER `beam` IS MERGED.

Evidence (15 Dec 20:35, GPU, batch 256, smoke store, scripts/shakedown_step7.py at c529dce; out/step7/shakedown_gpu/b256.json):
nano5 524 (fp32) / 514 (bf16) samples/s, nano15 280 / 505. Split of one nano15 bf16 step: GRU forward 117 ms (its backward is extra),
everything else 99 ms forward + 109 ms backward. `BrainV1.open_state_of` walks every sample token by token in Python.
Also: under CPU autocast the NLL comes out in bf16 steps (17.000000, 15.8125, 16.75 against 17.0215, 15.7972, 16.7566 in fp32).
A selection rule and a 1 % gate must not run on bf16-rounded losses.

Part 1: batched GRU.
- `BrainV1.open_states_batch(open_rows: list[list[rows]]) -> (B, d)`: equals `torch.stack([open_state_of(r) for r in
  open_rows])`. Build flat index tensors once (type, class weights per head key, residual x res_vec, sample, step), sum
  the embeddings with index_add (or similar), then step the SAME `self.gru` cell over (B_active, d) for t = 0..T-1.
  Zero-length samples give zeros. PART resets the state as open_step does (it is always the first token; assert it).
- `forward` uses it when `open_state` is absent. `open_state_of`, `open_step` and `open_states` stay (search, reference).
- The parameters and state_dict keys do not change: existing checkpoints load and give the same outputs.
- Index building may move into `samples.collate` (as plain tensors, so that it can run before the device copy) if that is
  faster; then every caller that builds b without it must still work.
- Tolerance, fixed now (batched matmuls may differ in the last bits; no real run exists yet, so no result is affected):
  fp32 CPU: states max abs diff <= 1e-5; loss rel diff <= 1e-6; every parameter gradient rel L2 diff <= 1e-4.
Part 2: fp32 loss.
- Logits go to float32 before every log-softmax, cross-entropy and Huber term in `loss` (token, fields, pointer,
  residual, blueprint), so the reported and selected NLL are full precision under autocast. With autocast off the
  results must be byte-identical to before (logits are already fp32). Do the cast in one place where possible.
Part 3: after part 1, profile once more. Remove avoidable GPU syncs in `loss` (`rows.any()`, `int(use.sum())` per field) ONLY
if they cost > 5 % of the step, with identical results.

Do not change: the architecture, sampling order, optimizer, masks, value head, decoder, any bar.
Tests (tests/test_train_speed.py): the tolerances above on the 7 examples' samples (all positions) at d=64 and for nano5; mixed
lengths incl. empty; a checkpoint round trip; under CPU bf16 autocast the per-token NLL is float32 and not rounded to
bf16; with autocast off the loss is byte-identical to a frozen reference made before your change.
Mutation-check: a wrong step mask (state updated after a sample's last token) -> fails; dropping the residual term -> fails.
Measure (no GPU access in your sandbox: CPU only): shakedown_step7.py --presets nano5,nano15 --dtypes fp32 --batch 64
--steps 10 --warmup 2 --threads 4 before and after. The senior measures the GPU at review. Goal there: >= 1.7x nano15 bf16.
Check: /home/arjun/polyzero/.venv/bin/python -m pytest -q -W ignore tests/test_train_speed.py tests/test_brain_v1.py tests/test_decode_v1.py tests/test_shakedown_step7.py
