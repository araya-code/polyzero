# Contamination stage A calibration (advisor 15 Dec item 10), 15 Dec ~03:55 IST

- Set: 2,700 programs (4 pilot kinds x their budgets x plain/varied/hard x seeds 20000-20099) vs the 45 + 7.
- Pairs: 20k random pairs plus every pair with A >= .6 (6,302 such pairs). In total 25,397 pairs were decided by the exact batched path (rasterise_many native, both directions).
- Result: **max |A - exact| = 0.0** (p99 0.0). Bar <= .015: PASS. No exact >= .80 pair had A < .77.
- Independent check (`contam_crosscheck_heldout.py`): 24 random program-ref pairs, A vs `heldout.cross` both ways on the torch silhouettes path. Max diff 0.0.
- Why it is exact: the rig is orthographic and depends only on (centre, radius), so scaling b to a's bounding sphere and rendering it in a's rig gives the same pixels as b in its own rig.
- Kept anyway: stage B (exact) re-decides every pair with A >= .77 (delta .03). It costs about nothing and guards against a future rig change (R9).
