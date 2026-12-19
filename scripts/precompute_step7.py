"""Step-7 data precompute (advisor review Q4): dataset rows -> step-7 records in a store (polyzero/data/store.py).

  python scripts/precompute_step7.py --programs OUT/programs.jsonl --manifest OUT/manifest.json --out out/step7/pre
       [--splits train,val_a,val_b] [--workers 16] [--limit N]

Each row is regenerated (kind, budget, preset, seed) and width-normalised exactly as build_dataset_v0 did, then
model.samples.program_samples (numpy reference kernel + reference raster, R4) and precompute.pack. A record is
{"type": "program", "id", "split", "cell", "hash"} + pack's record; its arrays live in the shard. The row's NF hash
must equal the regenerated program's (else the program is skipped and counted: provenance, R11). Held-out rows are
refused (R7). Writes OUT/precompute_meta.json: counts, bytes, CPU seconds, the programs/manifest sha256s.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_CFG = None


def _init():
    global _CFG
    import torch
    torch.set_num_threads(1)
    from polyzero.config import load_config
    _CFG = load_config()


def one(row):
    from polyzero import ir
    from polyzero.kernel import width_nf
    from polyzero.model.precompute import pack
    from polyzero.model.roles import part_roles, regenerate
    from polyzero.model.samples import program_samples
    t0 = time.process_time()
    try:
        prog, blueprint = regenerate(row["kind"], row["budget"], row["preset"], row["seed"], _CFG)
        nf, _, _ = width_nf.normalise(prog, _CFG, check=False)
        if ir.canonical_hash(nf, _CFG) != row["hash"]:
            return row, None, None, "hash_mismatch", time.process_time() - t0
        samples, tokens = program_samples(nf, _CFG, roles=part_roles(nf, blueprint))
        rec, arrays = pack(samples, tokens)
    except Exception as e:  # noqa: BLE001 - counted
        return row, None, None, f"error:{type(e).__name__}", time.process_time() - t0
    return row, rec, arrays, None, time.process_time() - t0


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--programs", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="train,val_a,val_b")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from polyzero.data.store import Store
    from polyzero.model import inputs
    try:
        inputs.refuse_held_out(a.programs, a.manifest, a.out)
    except ValueError as e:
        raise SystemExit(f"refusing: {e}") from None
    splits = {s.strip() for s in a.splits.split(",") if s.strip()}
    if "held_out" in splits:
        raise SystemExit("refusing held_out rows (R7)")
    if "test" in splits:
        raise SystemExit("refusing test rows (R7)")
    if not splits:
        raise SystemExit("refusing empty --splits")
    try:
        inputs.check_programs_manifest(a.programs, a.manifest)
    except ValueError as e:
        raise SystemExit(f"refusing: {e}") from None
    rows = [json.loads(x) for x in Path(a.programs).read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r["split"] in splits]
    if a.limit:
        rows = rows[:a.limit]
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists (one precompute per directory)")
    store = Store(out, create=True)
    w = store.writer("p0")
    counts, cpu, t0 = Counter(), 0.0, time.time()
    with mp.Pool(a.workers, initializer=_init) as pool:
        for n, (row, rec, arrays, err, sec) in enumerate(pool.imap(one, rows, chunksize=4)):
            cpu += sec
            if err:
                counts[err] += 1
                continue
            rid = f"{row['kind']}/{row['budget']}/{row['preset']}/{row['seed']}"
            w.add({"type": "program", "id": rid, "split": row["split"], "hash": row["hash"],
                   "cell": [row["kind"], row["budget"], row["preset"]], "step7": rec}, arrays)
            counts["ok"] += 1
            counts["positions"] += rec["n_positions"]
            if counts["ok"] % 500 == 0:
                w.commit()
                print(f"{n + 1}/{len(rows)} ok {counts['ok']} {time.time() - t0:.0f}s", flush=True)
    w.commit()
    store.merge()
    shard_bytes = sum(p.stat().st_size for p in (out / "shards").iterdir())
    meta = {"rows": len(rows), "counts": dict(counts), "cpu_s": round(cpu, 1), "wall_s": round(time.time() - t0, 1),
            "workers": a.workers, "shard_bytes": shard_bytes, "programs_sha256": sha(a.programs),
            "manifest_sha256": sha(a.manifest), "programs": str(Path(a.programs).resolve()),
            "manifest": str(Path(a.manifest).resolve()), "splits": sorted(splits)}
    if a.limit:
        meta["limit"] = a.limit
    (out / "precompute_meta.json").write_text(json.dumps(meta, indent=1))
    try:
        inputs.check_store_manifest(
            out,
            manifest=a.manifest,
            programs=a.programs,
            splits=None if a.limit else sorted(splits),
            require_complete=not a.limit,
            allow_empty=True,
        )
    except ValueError as e:
        raise SystemExit(f"refusing: {e}") from None
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
