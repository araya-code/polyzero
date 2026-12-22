"""Flywheel store (D34 §2, M2 step 2): the durable training data. Append-only, open format, versioned.

Layout under ROOT:
  meta.json                     {"schema_version": N}
  shards/<worker>-<n>.npz       arrays of the records in that shard (np.savez_compressed, never pickled)
  shards/<worker>-<n>.jsonl     the shard's records (sidecar; written after the npz, so a crash leaves no record)
  index.jsonl                   merged index of every committed record (rebuilt by merge(); temp file + rename)

Records are dicts with "type" in RECORD_TYPES and "id". A "program" record holds the canonical program, its source
(generator kind/seed/version or a file), licence and split; a "measure" record holds the RAW Judge measures of one
program under one set of versions (rescoring appends a new measure record, never overwrites); "edit"/"session" records
are the D35 personal-layer log; a "value" record holds one program's step-7 value children (labels + child inputs,
polyzero/model/value_data.py). Arrays (renders, per-part masks) belong to a record and live in its shard.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1
RECORD_TYPES = ("program", "measure", "edit", "session", "value")
SEP = "__"  # npz array name = <record id>__<array name>


class StoreError(Exception):
    pass


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_write(path, data: bytes):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def source_hash(*folders):
    """Content hash of the .py files under folders (sorted): a version that changes whenever the code does."""
    h = hashlib.sha256()
    for folder in folders:
        for p in sorted(Path(folder).rglob("*.py")):
            h.update(p.as_posix().split("polyzero/")[-1].encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def versions(cfg):
    """The versions a Judge measure depends on: PolyIR, Judge (code + judge/m1/render/limits/hidden config; judge
    carries judge.version, D48(1)) and kernel/renderer."""
    pkg = Path(__file__).resolve().parents[1]
    blocks = json.dumps({k: cfg.get(k) for k in ("judge", "m1", "render", "limits", "hidden")}, sort_keys=True, default=str)
    return {"polyir": cfg["polyir_version"],
            "judge": f"v{cfg['judge'].get('version', 0)}-" + source_hash(pkg / "judge") + "-"
                     + hashlib.sha256(blocks.encode()).hexdigest()[:8],
            "kernel": source_hash(pkg / "kernel", pkg / "render")}


class Store:
    def __init__(self, root, create=False):
        self.root = Path(root)
        meta = self.root / "meta.json"
        if not meta.exists():
            if not create:
                raise StoreError(f"no store at {self.root}")
            (self.root / "shards").mkdir(parents=True, exist_ok=True)
            _atomic_write(meta, json.dumps({"schema_version": SCHEMA_VERSION}).encode())
        got = json.loads(meta.read_text())["schema_version"]
        if got != SCHEMA_VERSION:
            raise StoreError(f"store schema_version {got} != {SCHEMA_VERSION}: migrate first")
        self._npz = {}

    def writer(self, worker):
        return ShardWriter(self, str(worker))

    def merge(self):
        """Rebuild index.jsonl from every committed shard (sidecar present, sha256 matching). -> list of orphan npz
        files (written but never committed: a crash between the two writes), which are ignored."""
        lines, orphans = [], []
        for npz in sorted((self.root / "shards").glob("*.npz")):
            side = npz.with_suffix(".jsonl")
            if not side.exists():
                orphans.append(npz.name)
                continue
            sha = _sha256(npz)
            for line in side.read_text().splitlines():
                rec = json.loads(line)
                if rec["shard_sha256"] != sha:
                    raise StoreError(f"{npz.name}: sha256 differs from its sidecar")
                lines.append(line)
        _atomic_write(self.root / "index.jsonl", ("\n".join(lines) + "\n" if lines else "").encode())
        return orphans

    def records(self, type=None, **where):
        path = self.root / "index.jsonl"
        if not path.exists():
            return
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            if (type is None or rec["type"] == type) and all(rec.get(k) == v for k, v in where.items()):
                yield rec

    def arrays(self, rec):
        """The record's arrays, loaded without pickle; the shard's sha256 is checked on first open."""
        z = self._shard(rec)
        pre = rec["id"] + SEP
        return {k[len(pre):]: z[k] for k in z.files if k.startswith(pre)}

    def named_arrays(self, rec, names):
        """Load only the requested members of a record's verified shard."""
        z = self._shard(rec)
        pre = rec["id"] + SEP
        return {name: z[pre + name] for name in names}

    def _shard(self, rec):
        name = rec["shard"]
        if name not in self._npz:
            path = self.root / "shards" / name
            if _sha256(path) != rec["shard_sha256"]:
                raise StoreError(f"{name}: sha256 differs from the index")
            self._npz[name] = np.load(path, allow_pickle=False)
        return self._npz[name]

    def measure(self, program_id, vers):
        """The latest measure of program_id taken under exactly these versions; refuses (StoreError) if none, so
        stale measures are never used for training after a Judge/kernel/PolyIR change: rescore first."""
        found = [r for r in self.records("measure", program=program_id) if r["versions"] == vers]
        if not found:
            raise StoreError(f"{program_id}: no measure under versions {vers} (rescore)")
        return found[-1]

    def unmeasured(self, vers):
        """Program ids with no measure under vers (what a rescore must do)."""
        done = {r["program"] for r in self.records("measure") if r["versions"] == vers}
        return [r["id"] for r in self.records("program") if r["id"] not in done]


class ShardWriter:
    """One worker's writer: add() records (+ arrays), commit() writes one shard. Never shares files with others."""

    def __init__(self, store, worker):
        if not worker or SEP in worker or "/" in worker:
            raise StoreError(f"bad worker name {worker!r}")
        self.store, self.worker = store, worker
        self.recs, self.arrs = [], {}

    def add(self, rec, arrays=None):
        if rec.get("type") not in RECORD_TYPES or not rec.get("id") or SEP in rec["id"]:
            raise StoreError(f"bad record {rec.get('type')!r} / {rec.get('id')!r}")
        if rec["type"] == "measure" and not {"program", "versions", "measures"} <= set(rec):
            raise StoreError("a measure record needs program, versions and measures")
        json.dumps(rec, allow_nan=False)  # JSON-clean now, not at commit
        for k, a in (arrays or {}).items():
            a = np.asarray(a)
            if a.dtype == object:
                raise StoreError(f"{rec['id']}.{k}: object arrays are not stored (no pickle)")
            self.arrs[rec["id"] + SEP + k] = a
        self.recs.append(dict(rec))

    def commit(self):
        """npz first (temp + rename), then the sidecar (temp + rename): a record exists only once both are on disk."""
        if not self.recs:
            return None
        shards = self.store.root / "shards"
        n = len(list(shards.glob(f"{self.worker}-*.npz")))
        while (shards / f"{self.worker}-{n}.npz").exists():
            n += 1
        npz = shards / f"{self.worker}-{n}.npz"
        tmp = shards / f"{self.worker}-{n}.tmp.npz"
        np.savez_compressed(tmp, **self.arrs)
        os.replace(tmp, npz)
        sha = _sha256(npz)
        side = "".join(json.dumps({**r, "shard": npz.name, "shard_sha256": sha}, sort_keys=True) + "\n" for r in self.recs)
        _atomic_write(npz.with_suffix(".jsonl"), side.encode())
        self.recs, self.arrs = [], {}
        return npz.name
