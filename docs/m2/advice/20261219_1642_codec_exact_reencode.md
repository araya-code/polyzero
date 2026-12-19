<!-- answered by claude opus xhigh | FINAL | 2026-12-19T16:45:09+05:30 -->
**APPROVE A WITH CHANGES.** A is right. It needs one cheap guard so the same failure can't come back silently, plus a measurement that the guard never fires.

**Why A is correct, not just a local fix.** The generator writes programs in relaxed normal form, and it converts world poses against the parent's *rounded* frame "so rounding never accumulates down the tree" (`polyzero/gen/grammar.py:10-14`). So for a generator part, the relaxed spelling is exactly the source ops, with no rounding at all. In the fallback, the strict-first order adds back the very accumulation the generator was built to avoid. If the fallback tries relaxed first, it gives the source program itself. Then `dec == source`, the second encode sees the same input, and it makes the same choices. That fixed point holds by construction for generator programs, and it explains your dv = 0.0 and the stable count of 10 PREs.

**Why the guard is needed.** I confirmed the R13 break. In `samples.py:108` and in the preflight at `build_dataset_v0.py:145-146`, `has_pre` is read from the second encode's tokens while the body ops come from `dec`. Suppose a part has a PRE in `dec` but none in the tokens. Then `_body_ops` matches the second body token to the PRE xform. Open-part features and rule-B width masks are then measured on the wrong local mesh, nothing reports it, and the inference path (`decode_v1.prefix_inputs`) disagrees with training. Programs that don't come from the generator (search results that later become training targets) are not covered by the fixed-point argument above.

**Required changes**

1. **Fallback order.** Inside the parent-first fallback, every part tries relaxed first, then strict. Leave the legacy pass exactly as it is (strict, then relaxed). Do this with one argument to `normal_ops` (for example `prefer_relaxed=False`), not a second copy of the loop. Everything else from the 16:36 ruling stays: the order depends only on the program, there is a final whole-program `_same`, and a failure raises `ValueError`.

2. **Spelling guard (a few lines; this is not B).**
   - In `samples.expert_tokens`, keep the first encode's tokens. If the second encode's token-type sequence differs, raise `ValueError`.
   - In `build_dataset_v0._check_frozen_codec`, compare `[x["t"] for x in tokens]` with the same list from `dec_tokens`. If they differ, return the new reason `"codec:respell"`.
   - This adds a check before anything is measured. It lowers no bar and changes no sample rules (R1-safe).

3. **Tests (mutation-checked).**
   - Keep the worker's extended test (expert token types equal direct token types; `decode(expert)` is within 1e-4 of the source). It must fail on the current strict-first fallback for small/plain/3 and small/varied/5.
   - Add a test that the guard raises when a part's spelling flips. Checking it against the strict-first fallback is enough.

4. **Measure before the full run** (this extends point 3 of the 16:36 ruling). Re-encode all 3,082 programs with the table codec and report:
   - (a) the programs whose direct tokens changed compared with HEAD (expected: exactly the 6);
   - (b) the number of times the guard fires (expected: 0, which covers the 3,076 legacy programs where the second encode works from `dec`, not the source);
   - (c) for the 6 programs in all 4 variants, the dv of `decode(expert)` against the source, which must be ≤ 1e-4.

   If (a) lists anything besides the 6, or (b) is above 0, stop and bring the list back. If (b) is above 0, the planned fix is B: pass the first encode's spelling for each part into the second encode. I will rule on that then, not now.

5. **Record it.**
   - The D-entry gains two lines: "the fallback prefers the program's relaxed spelling" and "the second encode must keep the first encode's token types (guard)".
   - The APPROACHES note gets the negative result: the strict-first chained fallback fixed the direct round trip but folded the PRE back in on the second encode (7.51e-5 → 1.17e-4 and 5.32e-5 → 1.035e-4).

**Rejected for now**
- **B:** it would be correct by construction, but it changes the codec API and both dataset call sites with no evidence yet that generator data needs it. It stays as the named fallback if (b) is above 0.
- **C:** it would ship a known silent R13 error into the training path, which trades quality for convenience.

No drift from DECISIONS.md, provided points 4 and 5 are done before the full 3,082 run under the unchanged D54 rule.
