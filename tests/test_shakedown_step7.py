"""Tests for scripts/shakedown_step7.py."""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import shakedown_step7  # noqa: E402


def _smoke_store(tmp_path):
    for candidate in (ROOT / "out/step7/smoke/pre", Path("/home/arjun/polyzero-m2/out/step7/smoke/pre")):
        if (candidate / "precompute_meta.json").exists():
            return candidate
    from polyzero import ir
    from polyzero.config import load_config
    from polyzero.data.store import Store
    from polyzero.model.precompute import pack
    from polyzero.model.samples import program_samples

    cfg = load_config()
    store_dir = tmp_path / "smoke_store"
    store = Store(store_dir, create=True)
    writer = store.writer("p0")
    for name in ("crate", "street_lamp"):
        samples, tokens = program_samples(ir.load(ROOT / "examples" / f"{name}.yaml"), cfg)
        rec, arrays = pack(samples, tokens)
        writer.add({"type": "program", "id": name, "split": "train", "step7": rec}, arrays)
    writer.commit()
    store.merge()
    (store_dir / "precompute_meta.json").write_text(json.dumps({"rows": 2, "splits": ["train"]}))
    return store_dir


def test_shakedown_smoke_store(tmp_path):
    store_dir = _smoke_store(tmp_path)
    out_path = tmp_path / "shakedown.json"
    shakedown_step7.main([
        "--store", str(store_dir),
        "--out", str(out_path),
        "--presets", "nano5",
        "--steps", "2",
        "--warmup", "1",
        "--batch", "8",
        "--threads", "1",
    ])
    assert out_path.exists()
    assert not list(tmp_path.glob("*.pt"))
    data = json.loads(out_path.read_text())
    assert set(data.keys()) == {"provenance", "threads", "device", "batch", "presets"}
    assert data["threads"] == 1
    assert data["device"] == "cpu"
    assert data["batch"] == 8
    assert {"git", "config_sha256", "fields_sha256", "store_meta_sha256"} <= set(data["provenance"].keys())
    assert list(data["presets"].keys()) == ["nano5"]
    row = data["presets"]["nano5"]
    assert set(row.keys()) == {
        "params", "samples_s", "ms_step_mean", "ms_step_p95", "loss_fp32", "loss_bf16", "rel_diff"
    }
    assert row["params"] > 0
    assert row["samples_s"] > 0
    assert row["ms_step_mean"] > 0
    assert row["ms_step_p95"] >= row["ms_step_mean"]
    assert math.isfinite(row["loss_fp32"])
    assert math.isfinite(row["loss_bf16"])
    assert math.isfinite(row["rel_diff"]) and row["rel_diff"] >= 0


@pytest.mark.parametrize("split", ["test", "val_b", "held_out"])
def test_refused_splits_exit_nonzero(tmp_path, split):
    with pytest.raises(SystemExit) as exc:
        shakedown_step7.main([
            "--store", str(tmp_path),
            "--out", str(tmp_path / "out.json"),
            "--split", split,
        ])
    assert exc.value.code != 0


@pytest.mark.parametrize("bad_path", ["targets/h1", "targets/h2", "targets/h1/sub"])
def test_refused_held_out_paths_exit_nonzero(tmp_path, bad_path):
    with pytest.raises(SystemExit) as exc:
        shakedown_step7.main([
            "--store", bad_path,
            "--out", str(tmp_path / "out.json"),
        ])
    assert exc.value.code != 0
