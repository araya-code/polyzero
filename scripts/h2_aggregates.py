"""H2 baseline aggregates (D45 R7, advisor 14 Dec): counts, means and marginal groups only. Never a prop name, program
or per-prop value; no crossed groups. Reads the gate rows, the set's families.yaml (schema: {prop name: family}, as
tests/test_h2.py) and an array flag computed from the truth programs by code.

  python scripts/h2_aggregates.py --rows out/h2_baseline/cpu16_s0/results.jsonl --folder targets/h2 --gallery 125
"""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import yaml

from polyzero import ir
from polyzero.config import load_config
from polyzero.bench.m1_gate import verdict


def group_line(label, rs):
    w = [r["seconds"] for r in rs]
    return (f"  {label:22s} n {len(rs):2d}  reach {sum(r['reach'] for r in rs):2d}  mean IoU "
            f"{statistics.mean(r['iou'] for r in rs):.3f}  wall mean {statistics.mean(w):6.1f} s max {max(w):6.1f} s")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--gallery", type=int, required=True, help="union gallery size, for the label only")
    a = ap.parse_args(argv)
    cfg = load_config()
    folder = Path(a.folder)
    rows = [json.loads(line) for line in open(a.rows)]
    names = {p.stem for p in folder.glob("[0-9a-z]*.yaml") if p.stem not in ("difficulty", "families")}
    assert {r["name"] for r in rows} <= names, "a row outside the set"
    m = cfg["m1"]
    g = [r for r in rows if r["tier"] in m["gate_tiers"]]
    v = verdict(rows, cfg, exported=all("export_ok" in r for r in rows))
    w = [r["seconds"] for r in rows]
    ident = sum(r["identified"] for r in g)
    print(f"rows {len(rows)}/{len(names)}; gated (tiers {m['gate_tiers']}) {len(g)}")
    print(f"GATE tiers {m['gate_tiers']}: reach {v['reach']}/{v['n']} (need {v['reach_need']}), identified {v['identified']}/{v['n']} "
          f"(need {v['identified_need']}), gate/export failures {len(v['broken'])}, over {m['gate_max_seconds']} s {len(v['slow'])} "
          f"-> {v['verdict']}")
    if all("identified_own_set" in r for r in g):
        print(f"identified: {ident}/{len(g)} on the {a.gallery}-prop union gallery, "
              f"{sum(r['identified_own_set'] for r in g)}/{len(g)} on the {len(names)}-prop own set")
    print(f"CLOCK rows {sum(bool(r.get('clock')) for r in rows)}; gate failures {sum(bool(r['failures']) for r in rows)}; "
          f"export failures {sum(r.get('export_ok') is False for r in rows)}")
    print(f"wall mean {statistics.mean(w):.1f} s, median {statistics.median(w):.1f} s, max {max(w):.1f} s")
    print(f"pre-registered ID bar for the policy (gate (a)): min(44, baseline ID - 1) = {min(44, ident - 1)}")
    groups = defaultdict(lambda: defaultdict(list))
    fam_path = folder / "families.yaml"
    fam = yaml.safe_load(fam_path.read_text()) if fam_path.exists() else None
    for r in rows:
        truth = ir.load(folder / f"{r['name']}.yaml")
        if fam is not None:
            groups["family"][fam[r["name"]]].append(r)
        groups["tier"][str(r["tier"])].append(r)
        groups["budget"][r["budget"]].append(r)
        arr = any(op.kind == "array" for part in truth.parts for op in part.ops)
        groups["array"]["array" if arr else "no array"].append(r)
    for kind in ("family", "tier", "budget", "array"):
        if kind in groups:
            print(f"by {kind}:")
            for k in sorted(groups[kind]):
                print(group_line(k, groups[kind][k]))


if __name__ == "__main__":
    main()
