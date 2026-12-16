"""Find drawn parameters that do nothing: change one entry of a kind's _params() and compare the blueprint.

  python scripts/gen_dead_params.py [KIND ...] [--seeds 15]

A 200-seed report cannot see this fault: the program is valid, but the variety the writer meant is missing.
Prints one line per parameter that has no effect in all seeds (DEAD, exit 1) or in most of them (partial, for a look).
A parameter that only steers later draws inside _params() is also reported: read the code before you call it a fault.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polyzero.gen import registry  # noqa: E402


def variants(v):
    """A few other values of v; the parameter counts as used when any of them changes the blueprint."""
    if isinstance(v, (bool, np.bool_)):
        return [not v]
    if isinstance(v, (int, np.integer)):
        return [v + 1, v - 1, v + 2]
    if isinstance(v, (float, np.floating)):
        return [v * 1.3 + 0.05, v * 0.6]
    return []


def shape(mod, p, budget, lv):
    try:
        bp = mod._blueprint(p, budget, lv)
    except Exception as e:  # an impossible value that raises was read: it counts as a change
        return f"error {type(e).__name__}"
    return repr(vars(bp))


def check(mod, seeds):
    """{(budget, parameter): (seeds without effect, seeds tested)} over the varied and hard presets."""
    out = {}
    for budget in mod.BUDGETS:
        lvs = [mod.LEVELS[-1], mod.LEVELS[len(mod.LEVELS) // 2]]  # a dense level can leave a part out
        for preset in ("varied", "hard"):
            for seed in range(seeds):
                p = mod._params(np.random.default_rng(seed), budget, preset)
                base = [shape(mod, p, budget, lv) for lv in lvs]
                for k, v in p.items():
                    alt = variants(v)
                    if not alt:
                        continue
                    dead = all(shape(mod, {**p, k: a}, budget, lv) == b for lv, b in zip(lvs, base) for a in alt)
                    d, n = out.get((budget, k), (0, 0))
                    out[budget, k] = (d + dead, n + 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kinds", nargs="*")
    ap.add_argument("--seeds", type=int, default=15)
    a = ap.parse_args(argv)
    reg, bad = registry(), 0
    for kind in a.kinds or sorted(reg):
        mod = reg[kind]
        if not all(hasattr(mod, n) for n in ("_params", "_blueprint", "LEVELS")):
            print(f"{kind}: SKIPPED (no _params/_blueprint)")
            continue
        try:
            res = check(mod, a.seeds)
        except Exception as e:
            print(f"{kind}: SKIPPED ({type(e).__name__}: {e})")
            continue
        names = list(dict.fromkeys(k for _, k in res))
        for k in names:
            rows = {b: r for (b, n), r in res.items() if n == k}
            if all(d == n for d, n in rows.values()):
                bad += 1
                print(f"{kind}: DEAD {k}")
            elif any(d > 0.5 * n for d, n in rows.values()):
                print(f"{kind}: partial {k} " + " ".join(f"{b} {d}/{n}" for b, (d, n) in rows.items()))
        print(f"{kind}: {len(names)} parameters checked", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
