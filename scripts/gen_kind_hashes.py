"""M2 step 6, advisor 15 Dec item 7: a grammar change between waves (or any fix after a merge) is accepted only if every
merged kind's canonical hashes are unchanged.

  python scripts/gen_kind_hashes.py record OUT.json [--seeds N]     per kind/budget/preset: sha256 over the canonical
                                                                     hashes of seeds 0..N-1 (a generator error counts
                                                                     as "error:<type>")
  python scripts/gen_kind_hashes.py compare OLD.json [--seeds N]    recompute and list every changed cell; exit 1 on
                                                                     any change or missing kind (new kinds are listed)
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def cell(job):
    from polyzero import ir
    from polyzero.gen import generate
    from polyzero.gen.grammar import config
    k, b, p, n = job
    cfg = config()
    h = hashlib.sha256()
    for s in range(n):
        try:
            h.update(ir.canonical_hash(generate(k, b, p, s, cfg), cfg).encode())
        except Exception as e:  # noqa: BLE001
            h.update(f"error:{type(e).__name__}".encode())
    return f"{k}/{b}/{p}", h.hexdigest()


def compute(n, workers):
    from polyzero.gen import registry
    jobs = [(k, b, p, n) for k, m in sorted(registry().items()) for b in m.BUDGETS for p in ("plain", "varied", "hard")]
    with mp.get_context("spawn").Pool(workers) as pool:
        return dict(pool.map(cell, jobs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["record", "compare"])
    ap.add_argument("file")
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    got = compute(a.seeds, min(a.workers, 4))
    if a.mode == "record":
        Path(a.file).write_text(json.dumps({"seeds": a.seeds, "cells": got}, indent=1, sort_keys=True))
        print(f"recorded {len(got)} cells")
        return
    old = json.loads(Path(a.file).read_text())
    assert old["seeds"] == a.seeds, "seed count differs from the record"
    changed = [c for c in old["cells"] if c in got and got[c] != old["cells"][c]]
    missing = [c for c in old["cells"] if c not in got]
    new = sorted(set(got) - set(old["cells"]))
    print(f"cells {len(old['cells'])}: changed {len(changed)}, missing {len(missing)}, new {len(new)}")
    for c in changed + missing:
        print("  CHANGED" if c in changed else "  MISSING", c)
    sys.exit(1 if changed or missing else 0)


if __name__ == "__main__":
    main()
