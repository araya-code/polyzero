"""M2 step 2: the flywheel store (round-trip, schema refusal, rescoring appends, crash safety, no pickle)."""
import json

import numpy as np
import pytest

from helpers import CFG
from polyzero.data.store import SCHEMA_VERSION, Store, StoreError, versions

V1 = {"polyir": 1, "judge": "j1", "kernel": "k1"}
V2 = {"polyir": 1, "judge": "j2", "kernel": "k1"}


def prog(i, split="train"):
    return {"type": "program", "id": f"p{i}", "split": split, "licence": "CC0",
            "source": {"kind": "barrel", "seed": i, "gen_version": 1}, "program": {"object": "barrel", "parts": []}}


def test_round_trip(tmp_path):
    s = Store(tmp_path, create=True)
    w = s.writer("w0")
    m = np.random.default_rng(0).random((11, 128, 128)) > 0.5
    w.add(prog(0), {"mask_final": np.packbits(m, axis=-1), "depth": np.arange(6, dtype=np.float16)})
    w.add(prog(1, "val"))
    w.commit()
    assert s.merge() == []
    got = list(s.records("program"))
    assert [r["id"] for r in got] == ["p0", "p1"] and got[0]["source"]["seed"] == 0
    a = s.arrays(got[0])
    assert np.array_equal(np.unpackbits(a["mask_final"], axis=-1).astype(bool), m) and a["depth"].dtype == np.float16
    assert [r["id"] for r in s.records("program", split="val")] == ["p1"]
    assert Store(tmp_path).arrays(got[1]) == {}


def test_schema_mismatch_refused(tmp_path):
    Store(tmp_path, create=True)
    (tmp_path / "meta.json").write_text(json.dumps({"schema_version": SCHEMA_VERSION + 1}))
    with pytest.raises(StoreError, match="migrate"):
        Store(tmp_path)
    with pytest.raises(StoreError):
        Store(tmp_path / "missing")


def test_rescore_appends_and_stale_measures_are_refused(tmp_path):
    s = Store(tmp_path, create=True)
    w = s.writer("gen")
    w.add(prog(0))
    w.add({"type": "measure", "id": "m0", "program": "p0", "versions": V1, "measures": {"iou": 0.9}})
    w.commit()
    s.merge()
    assert s.measure("p0", V1)["measures"]["iou"] == 0.9
    with pytest.raises(StoreError, match="rescore"):
        s.measure("p0", V2)
    assert s.unmeasured(V2) == ["p0"]
    r = s.writer("rescore")
    r.add({"type": "measure", "id": "m0v2", "program": "p0", "versions": V2, "measures": {"iou": 0.8}})
    r.commit()
    s.merge()
    assert s.measure("p0", V2)["measures"]["iou"] == 0.8 and s.measure("p0", V1)["measures"]["iou"] == 0.9
    assert s.unmeasured(V2) == []


def test_crash_between_writes_leaves_no_record_and_corruption_is_caught(tmp_path):
    s = Store(tmp_path, create=True)
    w = s.writer("w0")
    w.add(prog(0), {"x": np.zeros(3)})
    name = w.commit()
    (tmp_path / "shards" / name).with_suffix(".jsonl").unlink()  # crash after the npz, before the sidecar
    assert s.merge() == [name] and list(s.records()) == []
    w.add(prog(1), {"x": np.ones(3)})
    name = w.commit()
    s.merge()
    rec = next(s.records("program", id="p1"))
    path = tmp_path / "shards" / name
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(StoreError, match="sha256"):
        Store(tmp_path).arrays(rec)
    with pytest.raises(StoreError, match="sha256"):
        s.merge()


def test_no_pickle_and_bad_records_refused(tmp_path):
    w = Store(tmp_path, create=True).writer("w0")
    with pytest.raises(StoreError, match="pickle"):
        w.add(prog(0), {"bad": np.array([{"a": 1}], dtype=object)})
    for bad in ({"type": "other", "id": "x"}, {"type": "program", "id": ""}, {"type": "program", "id": "a__b"},
                {"type": "measure", "id": "m", "program": "p"}):
        with pytest.raises(StoreError):
            w.add(bad)
    with pytest.raises(ValueError):
        w.add({"type": "program", "id": "n", "v": float("nan")})
    with pytest.raises(StoreError):
        Store(tmp_path).writer("a/b")


def test_versions_track_code_and_config():
    v = versions(CFG)
    assert v["polyir"] == CFG["polyir_version"] and len(v["kernel"]) == 16
    other = {**CFG, "judge": {**CFG["judge"], "res": CFG["judge"]["res"] + 1}}
    assert versions(other)["judge"] != v["judge"] and versions(other)["kernel"] == v["kernel"]


def test_versions_carry_the_judge_version():  # D48(1)
    assert versions(CFG)["judge"].startswith(f"v{CFG['judge']['version']}-")
