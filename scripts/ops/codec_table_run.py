"""Check the frozen field table on D54 run 3 plus the two radial-array kinds through seed 199."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from polyzero.gen.grammar import config
from polyzero.model import actions as A, fields as F
from polyzero.model.roles import decoded_roles, part_roles, regenerate
from scripts.codec_bakeoff import _load, sources

RADIAL_KINDS = ("gazebo", "stone_gateway")
BAKEOFF_SIZE = 3082


def _one(job):
    name, src = job
    cfg = config()
    c = F.codec_options(F.table())
    angles = ()
    try:
        if src[0] == "gen":
            prog, blueprint = regenerate(*src[1:], cfg)
            roles = part_roles(prog, blueprint)
        else:
            prog, roles = _load(src, cfg), None
        tokens = A.encode(prog, cfg, c=c, roles=roles)
        angles = {tok["angle"] for tok in tokens if tok["t"] == "ARRAY" and tok["mode"] == "radial"}
        dec = A.decode(tokens, cfg, c=c)
        if reason := F.check_roundtrip(tokens, cfg, c, decoded=dec):
            return name, reason, angles
        dec_tokens = A.encode(dec, cfg, c=c, roles=decoded_roles(tokens, dec.parts))
        return name, F.check_roundtrip(dec_tokens, cfg, c), angles
    except Exception as e:  # Each source error is counted and fails the run.
        return name, f"{type(e).__name__}: {e}", angles


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bakeoff-rows", required=True, type=Path)
    ap.add_argument("--workers", type=int, choices=range(1, 15), default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "docs/m2/step6/codec_table_run.json")
    a = ap.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("PYTHONHASHSEED=0 required")
    raw = a.bakeoff_rows.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    names = {row["name"] for row in rows}
    if len(rows) != BAKEOFF_SIZE or len(names) != BAKEOFF_SIZE or any("error" in row for row in rows):
        sys.exit("expected the complete D54 run 3 pool")
    kinds = sorted({name.split("/")[0] for name in names if name.count("/") == 3})
    base = dict(sources(kinds, 10))
    if base.keys() != names:
        sys.exit("D54 run 3 source names differ")
    radial = {name: src for name, src in sources(RADIAL_KINDS, 200) if src[0] == "gen"}
    jobs = base | radial
    counts, failures, angles = Counter(), {}, set()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for i, (name, reason, measured) in enumerate(pool.imap_unordered(_one, jobs.items(), chunksize=1), 1):
            angles.update(measured)
            if reason:
                counts[reason.split(": ", 1)[0]] += 1
                failures[name] = reason
                if len(failures) <= 15:
                    print(f"{name}: {reason}", flush=True)
            if i % 100 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} checked, {len(failures)} failures", flush=True)
    result = {
        "bakeoff_rows_sha256": hashlib.sha256(raw).hexdigest(),
        "table_sha256": hashlib.sha256(F.TABLE.read_bytes()).hexdigest(),
        "bakeoff": len(base), "radial": len(radial), "overlap": len(base.keys() & radial.keys()),
        "checked": len(jobs), "pass": len(jobs) - len(failures), "fail": len(failures),
        "radial_kinds": list(RADIAL_KINDS), "radial_seeds": [0, 199], "radial_angles": sorted(map(float, angles)),
        "failures_by_reason": dict(counts), "failures": failures,
    }
    a.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return bool(failures)


if __name__ == "__main__":
    sys.exit(main())
