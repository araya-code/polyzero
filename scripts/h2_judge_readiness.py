"""Judge v1 readiness of a held-out set, COUNTS ONLY (D48(1) (a'), D45 R7). For Arjun to run on targets/h2: Claude never
opens that folder. Prints, per hidden rule, how many targets fail and the max value over the set, plus the margin check
(every max <= limit - .05). Never prints a prop name, program or per-prop value.

  PYTHONHASHSEED=0 python scripts/h2_judge_readiness.py --folder targets/h2 > docs/m2/h2_baseline/judge_v1_readiness.txt
"""
import argparse
from collections import Counter
from pathlib import Path

from polyzero import ir
from polyzero.config import load_config
from polyzero.judge.hidden import hidden_failures, measure
from polyzero.kernel import build

RULES = {"hidden_part": ("shell", "max_shell_fraction"), "duplicate_surface": ("coincident_shell", "max_coincident_shell_fraction"),
         "hidden_area": ("enclosed_area", "max_enclosed_area_fraction")}
MARGIN = 0.05


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    a = ap.parse_args(argv)
    cfg = load_config()
    h = cfg["hidden"]
    paths = [p for p in sorted(Path(a.folder).glob("[0-9a-z]*.yaml")) if p.stem not in ("difficulty", "families")]
    fails, worst, errors, any_fail = Counter(), {k: 0.0 for k, _ in RULES.values()}, 0, 0
    for p in paths:
        try:
            parts = build(ir.load(p), cfg)
            codes = {f.code for f in hidden_failures(parts, cfg)}
            m = measure(parts, cfg)
        except Exception:  # noqa: BLE001 - counted, never named
            errors += 1
            continue
        fails.update(codes & (set(RULES) | {"self_intersection"}))
        any_fail += bool(codes)
        worst = {k: max(v, m[k]) for k, v in worst.items()}
    print(f"judge v{cfg['judge']['version']}: {len(paths)} targets, build errors {errors}, failing any hidden rule {any_fail}")
    ok = errors == 0 and any_fail == 0
    for rule, (key, limit_key) in RULES.items():
        limit = h[limit_key]
        margin_ok = worst[key] <= limit - MARGIN
        ok &= margin_ok
        print(f"  {rule:18s} failing {fails[rule]:2d}  max {key} {worst[key]:.3f}  limit {limit:.2f}  "
              f"margin >= {MARGIN}: {'yes' if margin_ok else 'NO'}")
    print(f"  self_intersection  failing {fails['self_intersection']:2d}")
    print(f"READINESS {'OK -> freeze' if ok else 'STOP -> Arjun + advisor (no further raise)'}")


if __name__ == "__main__":
    main()
