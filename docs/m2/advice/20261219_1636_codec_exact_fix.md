<!-- answered by claude opus xhigh | FINAL | 2026-12-19T16:38:23+05:30 -->
**APPROVE WITH CHANGES.** Option (A) is right in substance, but it needs a sharper root cause, a trigger defined by a build rather than by arithmetic, and a fallback order that always gives the same answer. As written it is not safe "by construction".

**Root cause.** `normal_ops` (`polyzero/model/normal_form.py:99`) checks each part's rewrite by itself, with every other part left original. Each part may use the whole `TOL_M` = 1e-4 budget, which is also the D54 gate. Four-decimal rounding of a composed pose costs up to about 5e-5 m per level, so a rewritten parent and a rewritten child can add up past 1e-4. That is what happens with stripes_a → flaps (5.88e-5 + 5.84e-5 = 1.17e-4). So the per-part check does not guarantee the whole program is within tolerance, and the fix belongs in `normal_form.py`, not the codec. Deeper chains in the dataset's wider seed range will hit this again, so the fix must be general and not tied to market_stall.

**Required changes**

1. **Trigger.** Use the existing whole-program reference build: `_same(ref, build(program with every part in its chosen spelling))`, which checks faces, vertices and child frames at `TOL_M`. Do not sum "PRE contributions". The code must not name kinds or parts or hard-code numbers.

2. **One program-level function in `normal_form.py`** (for example `normal_program(program, cfg, ref, *, op_prefix)` → `{name: (status, ops)}`). Both `actions.encode` and `check()` must call it, so the encoder and the expressibility report agree:
   - a. Legacy pass: choose each part's spelling exactly as today.
   - b. Build the whole program with those spellings. If `_same` passes, return the legacy result unchanged.
   - c. Otherwise, chained pass in parent-first order. Each part tries strict, then relaxed. It is checked against `ref` with every part already decided in its chosen spelling and every later part still original. The first spelling that passes wins. No backtracking, no new spellings, no new tokens.
   - d. If any part has no passing spelling, or a final whole-program `_same` assert fails, raise `ValueError`. The bake-off counts that as an exact-gate miss and the dataset builder counts it as an encode error. It is never quietly dropped from the pool (R1).
   - The order must depend on the program alone, never on the `order`/`d` overrides that value labels pass in. A part's outcome depends only on its ancestors' spellings, so any parent-first order gives the same result. Using the program's own `part_order` is fine.

3. **"Preserves the 3,076" must be measured, not claimed.** `_same` also checks frames and faces, which the vertex gate does not, so some of the 3,076 could fail step 2b and change spelling. Re-encode all 3,082 programs (spelling does not depend on the variant) and report:
   - every program whose tokens changed;
   - token identity for the rest.

   If anything outside the 6 changes, stop and bring the list back for a ruling before the full run. No dataset has been built on the current encoding, so such a change is not forbidden, but it must be seen first.

4. **R2 / D57.** The new builds must use the same `prefix=op_prefix` path. Add a test that `encode` gives identical tokens with and without `op_prefix` on the market_stall cases.

5. **Tests (mutation-checked, so they fail on the old code).**
   - The worker's regression test, extended to small and medium, plain/3, varied/5 and hard/5, in all 4 variants.
   - A test that every normal-form program passes whole-program `_same`: the 7, the 45, and seed 0 of every registered kind × budget.
   - Then the bake-off on market_stall only, then the **new full 3,082 run** under the unchanged D54 rule. The codec freeze waits for that run.

6. **Record it.** Add a D-entry before the new run ("normal form is verified per program, not per part; `TOL_M` and the 1e-4 gate unchanged") and an APPROACHES note on why per-part tolerance does not add up safely. This is not a bar change: `TOL_M`, the gate and the pool stay as they are (R1).

**Rejected**
- **(B):** it changes every passing encoding with no evidence that it is needed. It can be raised after M2 with data on how many programs each form can express.
- **(C):** the generator's programs are valid IR inside the codec's stated ranges, and the codec must handle the seen programs (R3). A generator change would also force new reports and reference hashes for nothing.

There is no drift from DECISIONS.md, provided points 3 and 6 are done before the run.
