"""D58a checks against the dict loader through the real CPU collation and training paths."""
import hashlib
import json
import random
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch

from polyzero import ir
from polyzero.config import load_config
from polyzero.data.store import Store
from polyzero.model.ckpt import Checkpoints, SampleStream
from polyzero.model.precompute import index_positions, pack, unpack, unpack_one
from polyzero.model.samples import program_samples
from scripts import train_step7 as trainer


@pytest.fixture(scope="module")
def store_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("loader-store")
    store = Store(path, create=True)
    cfg = load_config()
    examples = Path(__file__).resolve().parents[1] / "examples"
    for names, shard in [("crate watchtower", "first"), ("street_lamp well", "second")]:
        writer = store.writer(shard)
        for name in names.split():
            samples, tokens = program_samples(ir.load(examples / f"{name}.yaml"), cfg)
            rec, arrays = pack(samples, tokens)
            writer.add({"id": name, "type": "program", "split": "train", "step7": rec}, arrays)
        writer.commit()
    store.merge()
    (path / "precompute_meta.json").write_text("{}")
    return path


def assert_exact(a, b):
    assert type(a) is type(b)
    if isinstance(a, dict):
        assert list(a) == list(b)
        for key in a:
            assert_exact(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_exact(x, y)
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    elif torch.is_tensor(a):
        assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    elif isinstance(a, float):
        assert struct.pack("d", a) == struct.pack("d", b)
    else:
        assert a == b


def test_unpack_one_matches_every_position(store_path):
    store = Store(store_path)
    found_multiple_poses = False
    for record in store.records("program"):
        rec = record["step7"]
        arrays = store.arrays(record)
        expected = unpack(rec, arrays)
        found_multiple_poses |= len(rec["state_parts"]) >= 3
        assert any(s["open_rows"] for s in expected)
        indexed = index_positions(arrays)
        assert indexed["n_posed"].dtype == indexed["part_start"].dtype == np.int32
        for j, sample in enumerate(expected):
            assert_exact(unpack_one(rec, arrays, j), sample)
            assert_exact(unpack_one(rec, indexed, j), sample)
    assert found_multiple_poses


def test_prefetched_batches_match_across_seam_and_resume(store_path, monkeypatch):
    store = Store(store_path)
    old_progs, ids = trainer.load(store, "train")
    old = SampleStream([s for prog in old_progs for s in prog], 173)
    batch = len(old.samples) // 2 + 1
    records = list(store.records("program"))
    reads = Counter()
    named = store.named_arrays

    def track(rec, names):
        if names == trainer.PackedSplit.CANVASES:
            reads[rec["id"]] += 1
        return named(rec, names)

    monkeypatch.setattr(store, "named_arrays", track)
    with ThreadPoolExecutor(max_workers=1) as executor:
        packed = trainer.PackedSplit(store, records, executor, cache_canvases=False)
        assert_exact(packed.collate([0, 0]), trainer.collate([old.samples[0]] * 2))
        assert reads == {ids[0]: 1}
        new = trainer.PrefetchedStream(packed, 173, batch)
        for step in range(6):
            assert_exact(new.take(prefetch=step < 5), trainer.collate(old.take(batch)))
            assert new.state_dict() == old.state_dict()
            if step == 2:
                state = new.state_dict()
                assert state["epoch"] == 1 and state["cursor"] > 0
                new = trainer.PrefetchedStream(packed, 173, batch)
                new.load_state_dict(state)
    assert old.epoch >= 2


def test_cpu_nll_and_weights_match_after_resume(store_path, tmp_path, monkeypatch):
    def launch(out, *extra):
        trainer.main(["--store", str(store_path), "--preset", "nano5", "--out", str(out),
                      "--device", "cpu", "--samples", "8", "--batch", "2", "--fixed-steps",
                      "--val-split", "train", "--val-limit", "1", "--no-canaries", *extra])

    def results(out):
        ckpt = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        sha = hashlib.sha256()
        for tensor in ckpt["model"].values():
            sha.update(tensor.contiguous().numpy().tobytes())
        rows = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
        evals = [r for r in rows if r["event"] == "eval"]
        assert [r["step"] for r in evals] == [1, 2, 3, 4]
        assert all(r["vmhwm_kib"] > 0 for r in evals)
        return [struct.pack("d", r["exact_val_nll"]) for r in evals], sha.hexdigest()

    save = Checkpoints.save

    def interrupt(self, identity, model, opt, sched, stream, state, device, best=None, **kwargs):
        save(self, identity, model, opt, sched, stream, state, device, best, **kwargs)
        if state["step"] == 2:
            raise InterruptedError("checkpoint boundary")

    old, new, switched = (tmp_path / name for name in ("dicts", "packed", "switched"))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        launch(old, "--loader", "dicts")
        with monkeypatch.context() as m:
            m.setattr(Checkpoints, "save", interrupt)
            for out, args in [(new, ()), (switched, ("--loader", "dicts"))]:
                with pytest.raises(InterruptedError, match="checkpoint boundary"):
                    launch(out, "--ck-every-s", "0", *args)
        for out in (new, switched):
            launch(out, "--ck-every-s", "0", "--resume")
            assert results(out) == results(old)
    finally:
        torch.set_num_threads(threads)


def test_uint32_shuffle_matches_python_lists_for_two_epochs():
    size, seed = 127, 1681
    stream = SampleStream(range(size), seed, compact=True)
    for epoch in range(2):
        expected = list(range(size))
        random.Random(seed + epoch).shuffle(expected)
        assert stream.order.dtype == np.uint32
        assert stream.order.tolist() == expected
        assert stream.take(size) == expected
        assert stream.state_dict() == {"epoch": epoch + 1, "cursor": 0}
