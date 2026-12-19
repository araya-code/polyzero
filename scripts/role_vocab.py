"""Measure exact top-level blueprint roles on the 48 train kinds (D59)."""
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polyzero.gen import PRESETS
from polyzero.gen.grammar import config
from polyzero.model.roles import regenerate

SEEDS = range(3)
MIN_KINDS = 3
OUTPUT = ROOT / "docs/m2/step6/role_vocab.json"


def measure():
    families = yaml.safe_load((ROOT / "docs/m2/kinds_v1.yaml").read_text())["families"]
    train = {kind["name"]: kind["budgets"] for family in families.values() for kind in family["train"]}
    counts = Counter()
    kinds = defaultdict(set)
    programs = 0
    for kind, budgets in sorted(train.items()):
        for budget in budgets:
            for preset in PRESETS:
                for seed in SEEDS:
                    prog, blueprint = regenerate(kind, budget, preset, seed, config())
                    assert {p.name for p in prog.parts} == {p.name for p in blueprint.parts}, kind
                    programs += 1
                    for part in blueprint.parts:
                        counts[part.role] += 1
                        kinds[part.role].add(kind)
    vocab = ["other"] + sorted(role for role, names in kinds.items() if role != "other" and len(names) >= MIN_KINDS)
    other = sum(counts[role] for role in (counts.keys() - set(vocab)) | {"other"})
    return {
        "kinds": sorted(train), "seeds": list(SEEDS), "presets": list(PRESETS), "programs": programs,
        "min_kinds": MIN_KINDS, "roles": vocab, "counts_per_role": dict(counts),
        "kinds_per_role": {role: sorted(names) for role, names in kinds.items()},
        "parts": counts.total(), "other_parts": other, "other_share": other / counts.total(),
    }


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("PYTHONHASHSEED=0 required")
    result = measure()
    output = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(output, end="")
    from polyzero.model.fields import table
    if result["roles"] != table()["roles"]:
        sys.exit("measured roles differ from the frozen vocabulary")
    OUTPUT.write_text(output)


if __name__ == "__main__":
    main()
