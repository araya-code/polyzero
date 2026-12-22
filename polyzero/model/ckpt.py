"""Deterministic sample streams and durable checkpoint pairs for the step-7 trainers."""
import fcntl
import hashlib
import json
import os
import random
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from ..data.store import Store, source_hash
from .inputs import check_store_manifest, refuse_held_out, sha256


class SampleStream:
    """A seeded permutation per epoch, with a full batch spanning the seam if needed."""

    def __init__(self, samples, seed, *, compact=False):
        if not len(samples):
            raise ValueError("training split has no samples")
        self.samples, self.seed = samples, seed
        self.compact = compact
        self.epoch, self.cursor = 0, 0
        self._shuffle()

    def _shuffle(self):
        self.order = (np.arange(len(self.samples), dtype=np.uint32) if self.compact
                      else list(range(len(self.samples))))
        random.Random(self.seed + self.epoch).shuffle(self.order)

    def state_dict(self):
        return {"epoch": self.epoch, "cursor": self.cursor}

    def load_state_dict(self, state):
        self.epoch, self.cursor = state["epoch"], state["cursor"]
        self._shuffle()

    def take(self, size):
        batch = []
        while len(batch) < size:
            end = min(len(self.order), self.cursor + size - len(batch))
            batch.extend(self.samples[i] for i in self.order[self.cursor:end])
            self.cursor = end
            if end == len(self.order):
                self.epoch += 1
                self.cursor = 0
                self._shuffle()
        return batch


def program_subset(records, limit):
    """Rank by the exact fractional position in each cell, breaking ties by id hash."""
    if not limit:
        return records
    cells = defaultdict(list)
    for row in records:
        cell = tuple(row["id"].split("/", 3)[:3])
        digest = hashlib.sha256(row["id"].encode()).hexdigest()
        cells[cell].append((digest, row["id"], row))
    ranked = [
        (Fraction(2 * rank + 1, 2 * len(cell)), digest, rid, row)
        for cell in cells.values()
        for rank, (digest, rid, row) in enumerate(sorted(cell, key=lambda entry: entry[:2]))
    ]
    return [row for *_, row in sorted(ranked, key=lambda entry: entry[:3])[:limit]]


def train_summary(ids):
    return {
        "train_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "train_programs": len(ids),
        "train_per_kind": dict(Counter(rid.split("/", 1)[0] for rid in ids)),
    }


def add_input_args(parser):
    parser.add_argument("--manifest", help="dataset manifest, if absent from precompute metadata")
    parser.add_argument("--programs", help="dataset programs.jsonl, if absent from precompute metadata")


def checked_store(path, training_meta):
    root = Path(path)
    refuse_held_out(root, root / "meta.json", root / "index.jsonl", root / training_meta)
    return Store(root)


def split_records(store, record_type, split):
    rows = list(store.records(record_type, split=split))
    for shard in {row["shard"] for row in rows}:
        refuse_held_out(store.root / "shards" / shard)
    return rows


def validate_inputs(a, policy_store, value_store=None):
    real = a.val_split == "val_a"
    if a.batch <= 0 or a.samples <= 0 or a.samples % a.batch:
        raise ValueError("--samples must be a positive multiple of --batch")
    if a.train_limit < 0 or a.val_limit < 0:
        raise ValueError("program limits must be nonnegative")
    if real and (a.val_limit or a.no_canaries or a.canaries_smoke_good_only):
        raise ValueError("val-A requires the full split and both canary directions")
    if not a.no_canaries and not (a.canaries and a.canaries_sha):
        raise ValueError("R5: give --canaries and --canaries-sha")
    if not real:
        return 0
    manifest, meta, programs = check_store_manifest(policy_store.root, a.manifest, a.programs, splits=["val_a"])
    if not manifest.get("canaries_sha256") or a.canaries_sha != manifest["canaries_sha256"]:
        raise ValueError("R5: --canaries-sha differs from the dataset manifest")
    if value_store is not None:
        value_meta = json.loads((value_store.root / "value_meta.json").read_text())
        if value_meta.get("programs_sha256") != meta["programs_sha256"]:
            raise ValueError("value store programs_sha256 differs from the policy store")
        seen = set()
        for row in value_store.records("value"):
            rid, split = row["id"], row["split"]
            if rid in seen or split not in ("train", "val_a") or programs.get(rid, {}).get("split") != split:
                raise ValueError(f"invalid value store record: {rid!r}")
            seen.add(rid)
        skipped = value_meta.get("skipped", {})
        if not isinstance(skipped, dict):
            raise ValueError("value store skipped programs must be an object")
        for rid, record in skipped.items():
            if (rid not in programs or rid in seen or not isinstance(record, dict)
                    or record.get("split") != programs[rid]["split"]
                    or not isinstance(record.get("reason"), str) or not record["reason"]):
                raise ValueError(f"invalid skipped value store program: {rid!r}")
        val_ids = {rid for rid, row in programs.items() if row["split"] == "val_a"}
        missing = val_ids - seen
        if missing - skipped.keys():
            raise ValueError("value store val-A split is incomplete: unlisted missing programs")
        if 100 * len(missing) > len(val_ids):
            raise ValueError("value store skipped more than 1% of val-A")
        return len(missing)
    return 0


def resume_identity(args, prov, train_info, root, **inputs):
    return {
        # The policy loaders use the same batch and checkpoint state in either mode.
        "args": {k: v for k, v in vars(args).items() if k not in ("resume", "out", "loader")},
        "provenance": prov,
        "code_sha": source_hash(root / "polyzero", root / "scripts"),
        "train": train_info,
        "inputs": {k: sha256(v) for k, v in inputs.items()},
    }


def seed_rng(seed):
    random.seed(seed)
    np.random.seed(seed % (1 << 32))
    torch.manual_seed(seed)


def rng_state(device):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(payload, path, dir_fd):
    """Replace a checkpoint only after the temporary file's contents are durable."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
        tmp = Path(f.name)
        try:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
            os.replace(tmp, path)
            os.fsync(dir_fd)
        finally:
            tmp.unlink(missing_ok=True)


class Checkpoints:
    """One writer per output directory. last.pt commits a recoverable best.pt update."""

    def __init__(self, path, resume, stage, **stage_fields):
        self.path, self.resume = Path(path), resume
        self.stage = {"stage": stage, **stage_fields}
        self.last = self.path / "last.pt"
        self.best = self.path / "best.pt"
        self.pending = self.path / ".best.next.pt"
        self.best_ref = None
        self.certification_pending = False

    def __enter__(self):
        refuse_held_out(self.path / "log.jsonl", self.last, self.best, self.pending,
                        self.path / "report_val.json")
        if self.path.exists() and not self.resume:
            raise ValueError(f"{self.path} exists (use --resume to continue that run)")
        self.path.mkdir(parents=True, exist_ok=self.resume)
        self.fd = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.resume and not self.last.is_file() and any(self.path.iterdir()):
                raise ValueError(f"refusing --resume: {self.path} has files but no last.pt")
        except BaseException:
            os.close(self.fd)
            raise
        return self

    def __exit__(self, *exc):
        os.close(self.fd)

    def restore(self, identity, model, opt, sched, stream):
        if not self.resume or not self.last.exists():
            return None
        saved = torch.load(self.last, map_location="cpu", weights_only=False)
        if any(saved.get(k) != v for k, v in self.stage.items()):
            raise ValueError("resume checkpoint stage or policy SHA differs")
        old_identity = saved.get("identity", {})
        for k, v in identity.items():
            if old_identity.get(k) != v:
                raise ValueError(f"resume checkpoint {k} differs")
        self.best_ref = saved["best"]
        self._publish_best()
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        stream.load_state_dict(saved["stream"])
        restore_rng(saved["rng"])
        return saved["state"]

    def _publish_best(self):
        if self.best_ref is None:
            if self.best.exists():
                raise ValueError("last.pt has no reference to existing best.pt")
        else:
            expected = self.best_ref["sha256"]
            if not self.best.is_file() or sha256(self.best) != expected:
                if not self.pending.is_file() or sha256(self.pending) != expected:
                    raise ValueError("best.pt SHA differs from last.pt")
                if torch.load(self.pending, map_location="cpu", weights_only=False).get("usable") is True:
                    # A resumed run checks canaries before publishing the interrupted certification.
                    self.certification_pending = True
                    return
                os.replace(self.pending, self.best)
                os.fsync(self.fd)
        self.pending.unlink(missing_ok=True)

    def save(self, identity, model, opt, sched, stream, state, device, best=None, *, certify=False):
        payload = None
        if best is not None:
            payload = {**best, **self.stage, "model": model.state_dict(), "step": state["step"], "usable": False}
        elif certify and self.best_ref is not None and not self.certification_pending:
            selected = torch.load(self.best, map_location="cpu", weights_only=False)
            if selected.get("usable") is not True:
                payload = {**selected, "usable": True}
        if payload is not None:
            atomic_save(payload, self.pending, self.fd)
            self.best_ref = {"step": payload["step"], "sha256": sha256(self.pending)}
        atomic_save({
            **self.stage, "identity": identity, "state": state, "best": self.best_ref,
            "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
            "stream": stream.state_dict(), "rng": rng_state(device),
        }, self.last, self.fd)
        if payload is not None or (certify and self.certification_pending):
            os.replace(self.pending, self.best)
            os.fsync(self.fd)
            self.certification_pending = False
