"""Judge v1 H2 rescore (D48(1) rule (iv), D45 R7): verdict-change COUNTS between two row files of the same set (v0
rescore vs v1 rescore), marginal by family and by tier only. Never prints a prop name, program or per-prop value.
Also checks that every non-failure field is unchanged (counts only) and prints C/E/N means/max over the v1 rows.

  python scripts/h2_verdict_changes.py --old out/h2_j1/rescore_v0/results.jsonl --new out/h2_j1/rescore_v1/results.jsonl \
      --folder targets/h2 > docs/m2/h2_baseline/rescore_j1_summary.txt
"""
import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import yaml

KEYS = ("iou", "reach", "identified", "runner_up", "margin", "identified_own_set", "runner_up_own_set", "margin_own_set",
        "parts", "tris")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--folder", required=True)
    a = ap.parse_args(argv)
    old = {r["name"]: r for r in map(json.loads, open(a.old))}
    new = {r["name"]: r for r in map(json.loads, open(a.new))}
    fam_path = Path(a.folder) / "families.yaml"
    fam = yaml.safe_load(fam_path.read_text()) if fam_path.exists() else {}
    print(f"rows old {len(old)} new {len(new)}; same names: {set(old) == set(new)}; "
          f"judge versions old {sorted({r.get('judge_version', 0) for r in old.values()})} "
          f"new {sorted({r.get('judge_version', 0) for r in new.values()})}")
    other = sum(any(old[n].get(k) != new[n].get(k) for k in KEYS) for n in old if n in new)
    print(f"rows with any non-failure field changed (must be 0): {other}")
    flips = {"clean -> failing": 0, "failing -> clean": 0, "failing -> failing (codes changed)": 0}
    codes, by = Counter(), defaultdict(Counter)
    for n in sorted(old):
        if n not in new:
            continue
        a0, a1 = set(old[n]["failures"]), set(new[n]["failures"])
        if a0 == a1:
            continue
        kind = ("clean -> failing" if not a0 else "failing -> clean" if not a1 else "failing -> failing (codes changed)")
        flips[kind] += 1
        codes.update(a1 - a0)
        by["family"][fam.get(n, "?")] += 1
        by["tier"][str(new[n]["tier"])] += 1
    print("verdict changes: " + ", ".join(f"{k} {v}" for k, v in flips.items()))
    print("new failure codes (counts): " + (", ".join(f"{k} {v}" for k, v in sorted(codes.items())) or "none"))
    for kind in ("family", "tier"):
        print(f"changes by {kind}: " + (", ".join(f"{k} {v}" for k, v in sorted(by[kind].items())) or "none"))
    hid = [r["hidden"] for r in new.values() if "hidden" in r]
    if hid:
        for k in sorted(hid[0]):
            xs = [h[k] for h in hid]
            print(f"  v1 {k:18s} mean {statistics.mean(xs):.3f} max {max(xs):.3f}")


if __name__ == "__main__":
    main()
