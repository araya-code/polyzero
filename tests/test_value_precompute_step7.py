"""Value precompute records the identity and reason of every dropped program."""
import json
import sys
from contextlib import nullcontext

from polyzero.data.store import Store
from scripts import value_precompute_step7 as precompute


def test_value_precompute_records_skipped_programs(tmp_path, monkeypatch):
    labels, programs, out = (tmp_path / name for name in ("labels.jsonl", "programs.jsonl", "out"))
    rows = [dict(kind="crate", budget=8, preset="plain", seed=seed, split=split, hash=str(seed))
            for seed, split in enumerate(("train", "val_a", "val_a"))]
    programs.write_text("".join(json.dumps(row) + "\n" for row in rows))
    labels.write_text("".join(json.dumps({"name": f"crate/8/plain/{row['seed']}", "split": row["split"],
                                         "sibling": {}, "error": None}) + "\n" for row in rows))

    class LocalPool:
        def imap(self, fn, jobs, chunksize):
            for row, group in jobs:
                error = {1: "no_children", 2: "hash_mismatch"}.get(row["seed"])
                record = None if error else {"n_children": 1, "child_errors": {}}
                yield row, record, {}, error, 0.0

        def Pool(self, *args, **kwargs):
            return nullcontext(self)

    monkeypatch.setattr(precompute.mp, "get_context", lambda *args: LocalPool())
    monkeypatch.setattr(sys, "argv", ["value_precompute", "--labels", str(labels),
                                      "--programs", str(programs), "--out", str(out)])
    precompute.main()
    meta = json.loads((out / "value_meta.json").read_text())
    assert meta["skipped"] == {
        "crate/8/plain/1": {"split": "val_a", "reason": "no_children"},
        "crate/8/plain/2": {"split": "val_a", "reason": "hash_mismatch"},
    }
    assert [row["id"] for row in Store(out).records("value")] == ["crate/8/plain/0"]
