"""Step-7 value data precompute (Q3/Q4): value_labels rows -> value records in a store.

  python scripts/value_precompute_step7.py --labels OUT/value_labels.jsonl --programs OUT/programs.jsonl
       --out out/step7/value [--workers 4]

Per program (label rows grouped by id): regenerated + width-normalised + NF-hash checked (as precompute_step7), the
table-codec tokens and target (decode_v1.TargetInfo), the policy samples (parent canvases), value_data.pack. Record:
{"type": "value", "id", "split", "step7v": pack's record}. Only train and val_a rows (R7). Kernel-error rows (label 0,
no sibling) carry no child and are counted, not stored. OUT/value_meta.json records counts, CPU s, input sha256s,
and the split and reason for each program skipped by precompute.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from collections import Counter, defaultdict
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


def one(job):
    row, labels = job
    from polyzero import ir
    from polyzero.kernel import width_nf
    from polyzero.model import value_data as VD
    from polyzero.model.decode_v1 import TargetInfo
    from polyzero.model.roles import part_roles, regenerate
    from polyzero.model.samples import program_samples
    t0 = time.process_time()
    try:
        prog, blueprint = regenerate(row["kind"], row["budget"], row["preset"], row["seed"], _CFG)
        nf, _, _ = width_nf.normalise(prog, _CFG, check=False)
        if ir.canonical_hash(nf, _CFG) != row["hash"]:
            return row, None, None, "hash_mismatch", time.process_time() - t0
        samples, tokens = program_samples(nf, _CFG, roles=part_roles(nf, blueprint))
        tgt = TargetInfo.of(nf, _CFG)
        sub = Counter()
        rec, arrays = VD.pack(labels, tokens, tgt, _CFG, {s["i"]: s["state"] for s in samples}, sub)
    except Exception as e:  # noqa: BLE001 - counted
        return row, None, None, f"error:{type(e).__name__}", time.process_time() - t0
    if rec:
        rec["child_errors"] = dict(sub)
    return row, rec, arrays, None if rec else "no_children", time.process_time() - t0


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--programs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from polyzero.data.store import Store
    by = defaultdict(list)
    counts = Counter()
    for line in open(a.labels):
        r = json.loads(line)
        if r.get("split") not in ("train", "val_a"):
            raise SystemExit(f"refusing a {r.get('split')} label row (R7)")
        by[r["name"]].append(r)
        counts["label_rows"] += 1
        if r["sibling"] is None:
            counts["no_child:" + str(r["error"])] += 1
    progs = {}
    for line in open(a.programs):
        r = json.loads(line)
        rid = f"{r['kind']}/{r['budget']}/{r['preset']}/{r['seed']}"
        if rid in by:
            progs[rid] = r
    missing = set(by) - set(progs)
    if missing:
        raise SystemExit(f"{len(missing)} labelled programs are not in --programs")
    jobs = [(progs[rid], by[rid]) for rid in sorted(by)]
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    store = Store(out, create=True)
    w = store.writer("v0")
    skipped = {}
    cpu, t0 = 0.0, time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool:
        for n, (row, rec, arrays, err, sec) in enumerate(pool.imap(one, jobs, chunksize=2)):
            cpu += sec
            rid = f"{row['kind']}/{row['budget']}/{row['preset']}/{row['seed']}"
            if err:
                counts[err] += 1
                skipped[rid] = {"split": row["split"], "reason": err}
                continue
            w.add({"type": "value", "id": rid, "split": row["split"], "step7v": rec}, arrays)
            counts["programs"] += 1
            counts["children"] += rec["n_children"]
            counts.update(rec["child_errors"])
            if counts["programs"] % 500 == 0:
                w.commit()
                print(f"{n + 1}/{len(jobs)} {dict(counts)} {time.time() - t0:.0f}s", flush=True)
    w.commit()
    store.merge()
    meta = {"counts": dict(counts), "cpu_s": round(cpu, 1), "wall_s": round(time.time() - t0, 1),
            "workers": a.workers, "labels_sha256": sha(a.labels), "programs_sha256": sha(a.programs),
            "shard_bytes": sum(p.stat().st_size for p in (out / "shards").iterdir()), "skipped": skipped}
    (out / "value_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({**meta, "skipped": len(skipped)}))


if __name__ == "__main__":
    main()
