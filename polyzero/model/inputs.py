"""Input and provenance guards for step-7 dataset, store, and checkpoint boundaries (R7/R11, bughunt #18/#14)."""
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from ..data.store import Store

FORBIDDEN_EVAL_SPLITS = ("test", "held_out")


def sha256(path):
    """Streaming SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def refuse_held_out(*paths):
    """Resolve each path (including symlinks) and refuse any target under targets/h1 or targets/h2 (R7)."""
    for raw in paths:
        if raw is None:
            continue
        p = Path(raw)
        candidates = (p, Path(os.path.abspath(p)), p.resolve())
        for cand in candidates:
            for part in (cand, *cand.parents):
                if part.name in ("h1", "h2") and part.parent.name == "targets":
                    raise ValueError(f"refusing held-out target path (targets/h1, targets/h2): {raw}")


def _program_id(row):
    return f"{row['kind']}/{row['budget']}/{row['preset']}/{row['seed']}"


def check_programs_manifest(programs_path, manifest_path):
    """Verify programs.jsonl against manifest.json (sha256, unique ids, total count, and per_kind split counts).

    Returns (manifest_dict, by_id_dict).
    """
    refuse_held_out(programs_path, manifest_path)
    p_path = Path(programs_path)
    m_path = Path(manifest_path)
    if not m_path.is_file():
        raise ValueError(f"manifest does not exist: {manifest_path}")
    if not p_path.is_file():
        raise ValueError(f"programs file does not exist: {programs_path}")
    try:
        manifest = json.loads(m_path.read_text())
    except ValueError as e:
        raise ValueError(f"invalid JSON in manifest {manifest_path}: {e}") from None
    if not isinstance(manifest, dict):
        raise ValueError(f"manifest is not a JSON object: {manifest_path}")

    want_sha = manifest.get("programs_sha256")
    got_sha = sha256(p_path)
    if not want_sha or got_sha != want_sha:
        raise ValueError(f"programs_sha256 mismatch: {got_sha} != {want_sha}")

    by_id = {}
    counts = defaultdict(Counter)
    total = 0
    for lineno, line in enumerate(p_path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as e:
            raise ValueError(f"invalid JSON in {programs_path}:{lineno}: {e}") from None
        if not isinstance(row, dict) or not {"kind", "budget", "preset", "seed", "split", "hash"} <= set(row):
            raise ValueError(f"malformed program row in {programs_path}:{lineno}")
        rid = _program_id(row)
        if rid in by_id:
            raise ValueError(f"duplicate program id in {programs_path}: {rid}")
        by_id[rid] = row
        counts[row["kind"]][row["split"]] += 1
        total += 1

    if manifest.get("programs") != total:
        raise ValueError(f"manifest program count {manifest.get('programs')} != actual {total}")
    got_per_kind = {k: dict(c) for k, c in sorted(counts.items())}
    want_per_kind = manifest.get("per_kind")
    if want_per_kind is not None and got_per_kind != want_per_kind:
        raise ValueError("manifest per_kind counts do not match programs.jsonl")
    return manifest, by_id


def check_store_manifest(store_root, manifest=None, programs=None, splits=None, require_complete=True,
                         record_type="program", allow_empty=False):
    """Verify a step-7 store against its manifest and programs.jsonl (sha256, split membership, completeness).

    Returns (manifest_dict, meta_dict, by_id_dict).
    """
    refuse_held_out(store_root, manifest, programs)
    root = Path(store_root)
    meta_path = root / "precompute_meta.json"
    refuse_held_out(meta_path, root / "meta.json", root / "index.jsonl")
    meta_path = meta_path.resolve()
    if not meta_path.is_file():
        raise ValueError(f"missing precompute_meta.json in store: {store_root}")
    try:
        meta = json.loads(meta_path.read_text())
    except ValueError as e:
        raise ValueError(f"invalid JSON in {meta_path}: {e}") from None
    if not isinstance(meta, dict):
        raise ValueError(f"precompute_meta.json is not a JSON object: {meta_path}")

    manifest_path = manifest or meta.get("manifest")
    programs_path = programs or meta.get("programs")
    if not manifest_path or not programs_path:
        raise ValueError(f"store {store_root} lacks manifest/programs references in precompute_meta.json")
    refuse_held_out(manifest_path, programs_path)

    want_m_sha = meta.get("manifest_sha256")
    got_m_sha = sha256(manifest_path) if Path(manifest_path).is_file() else None
    if not want_m_sha or got_m_sha != want_m_sha:
        raise ValueError(f"manifest_sha256 mismatch: {got_m_sha} != {want_m_sha}")

    want_p_sha = meta.get("programs_sha256")
    got_p_sha = sha256(programs_path) if Path(programs_path).is_file() else None
    if not want_p_sha or got_p_sha != want_p_sha:
        raise ValueError(f"programs_sha256 mismatch: {got_p_sha} != {want_p_sha}")

    manifest_doc, by_id = check_programs_manifest(programs_path, manifest_path)

    store = Store(root)
    seen_ids = set()
    by_split = defaultdict(set)
    guarded_shards = set()
    for rec in store.records(record_type):
        shard = rec.get("shard")
        if shard is not None and shard not in guarded_shards:
            refuse_held_out(root / "shards" / shard)
            guarded_shards.add(shard)
        rid = rec.get("id")
        if not rid or rid in seen_ids:
            raise ValueError(f"duplicate or missing record id in store: {rid!r}")
        seen_ids.add(rid)
        if rid not in by_id:
            raise ValueError(f"store record id not in manifest programs: {rid}")
        prog = by_id[rid]
        rec_split = rec.get("split")
        if rec_split in FORBIDDEN_EVAL_SPLITS:
            raise ValueError(f"forbidden split {rec_split!r} in store for {rid}")
        if rec_split != prog["split"]:
            raise ValueError(f"split mismatch for {rid}: store={rec_split!r}, manifest={prog['split']!r}")
        if "hash" in rec and rec["hash"] != prog["hash"]:
            raise ValueError(f"hash mismatch for {rid}: store={rec['hash']}, manifest={prog['hash']}")
        by_split[rec_split].add(rid)

    check_splits = list(splits) if splits is not None else list(meta.get("splits") or sorted(by_split))
    for s in check_splits:
        if s in FORBIDDEN_EVAL_SPLITS:
            raise ValueError(f"refusing forbidden split {s!r}")
        want_ids = {rid for rid, r in by_id.items() if r["split"] == s}
        got_ids = by_split.get(s, set())
        if not allow_empty and not got_ids:
            raise ValueError(f"store split {s!r} is empty")
        if require_complete and got_ids != want_ids:
            raise ValueError(f"store split {s!r} incomplete or mismatched vs manifest "
                             f"(got {len(got_ids)}, want {len(want_ids)})")
    return manifest_doc, meta, by_id


def check_value_stage(ckpt_dict, value_weight):
    """Refuse value_weight > 0 unless the checkpoint explicitly carries stage == 'value'."""
    if value_weight > 0:
        stage = ckpt_dict.get("stage", "policy")
        if stage != "value":
            raise ValueError(f"value_weight > 0 requires checkpoint stage == 'value', got {stage!r}")


def check_certified(ckpt_dict):
    """Refuse a checkpoint whose run did not pass its end canary check (the trainers then publish usable = True)."""
    if ckpt_dict.get("usable") is not True:
        raise ValueError("checkpoint is not marked usable: its training run did not finish with a passed canary check")
