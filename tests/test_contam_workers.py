"""Exactness and held-output isolation for parallel contamination rendering."""
import json
import pickle
import re
import shutil
import sys
from argparse import Namespace
from functools import partial
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gen_contamination as C  # noqa: E402

GEN = ("--gen", "treasure_chest:small:varied:0:20", "--gen", "market_stall:small:varied:0:20")


def _run_cli(monkeypatch, capfd, workers, *args):
    worker_args = ["--workers", str(workers)] if workers != 1 else []
    monkeypatch.setattr(sys, "argv", ["gen_contamination.py", *GEN, *args, *worker_args])
    C.main()
    stdout, stderr = capfd.readouterr()
    assert not stderr
    return stdout


def _without_timings(stdout):
    return re.sub(r"^(stage [AB]: .+), \d+s$", r"\1", stdout, flags=re.MULTILINE)


def test_seen_cli_is_byte_identical(monkeypatch, capfd, tmp_path):
    out = tmp_path / "seen.json"
    with monkeypatch.context() as legacy:
        legacy.setattr(C, "run", partial(C.run, compact=False))
        legacy_stdout = _run_cli(monkeypatch, capfd, 1, "--refs", "seen", "--out", str(out))
        legacy_bytes = out.read_bytes()

    serial_stdout = _run_cli(monkeypatch, capfd, 1, "--refs", "seen", "--out", str(out))
    assert out.read_bytes() == legacy_bytes
    assert len(json.loads(legacy_bytes)["rows"]) == 40

    parallel_stdout = _run_cli(monkeypatch, capfd, 3, "--refs", "seen", "--out", str(out))
    assert out.read_bytes() == legacy_bytes
    assert _without_timings(parallel_stdout) == _without_timings(serial_stdout) == _without_timings(legacy_stdout)


def test_run_is_byte_identical(capfd):
    ctx = C.Ctx(C.load_config())
    refs = C.load_refs(ctx, "seen", [])
    ids = C.program_ids(Namespace(programs=None, gen=GEN[1::2]))
    legacy_progs, *legacy_result = C.run(ctx, ids, refs, 0.03, compact=False)
    legacy_stdout = capfd.readouterr().out

    serial_progs, *serial_result = C.run(ctx, ids, refs, 0.03)
    serial_stdout = capfd.readouterr().out
    assert legacy_result[-1] > 0

    parallel_progs, *parallel_result = C.run(ctx, ids, refs, 0.03, workers=3)
    expected = pickle.dumps(legacy_result, protocol=5)
    assert pickle.dumps(parallel_result, protocol=5) == pickle.dumps(serial_result, protocol=5) == expected
    assert len(parallel_progs) == len(serial_progs) == len(legacy_progs) == 40
    for serial, parallel, legacy in zip(serial_progs, parallel_progs, legacy_progs):
        assert serial.keys() == parallel.keys() == {"packed", "hash", "program"}
        assert serial["hash"] == legacy["hash"]
        assert serial["packed"].tobytes() == legacy["packed"].tobytes()
        assert isinstance(serial["program"], bytes)
        assert len(serial["program"]) < serial["packed"].nbytes
        assert pickle.dumps(parallel, protocol=5) == pickle.dumps(serial, protocol=5)
    assert _without_timings(capfd.readouterr().out) == _without_timings(serial_stdout) == _without_timings(legacy_stdout)


def test_unpack_matches_original_render():
    ctx = C.Ctx(C.load_config())
    program = C.generate("treasure_chest", "small", "varied", 0, ctx.cfg)
    full = ctx.item(program)
    restored = C.unpack(full["packed"], ctx.res)
    assert restored.shape == full["sil"].shape == (ctx.orbit, ctx.res, ctx.res)
    assert restored.dtype == full["sil"].dtype == np.bool_
    assert restored.tobytes() == full["sil"].tobytes()


def test_seen_progress_is_flushed(monkeypatch):
    stdout = StringIO()
    stdout.flush = Mock()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(C, "generate", lambda *args: None)
    item = {"packed": np.zeros((1, 1), dtype=np.uint64), "hash": ""}
    ctx = SimpleNamespace(cfg=None, item=lambda *args, **kwargs: item)
    C.run(ctx, [("kind", "budget", "preset", 0)] * 2000, [], 0.03)
    assert [line.split()[0] for line in stdout.getvalue().splitlines()] == ["rendered", "stage", "stage"]
    assert stdout.flush.call_count == 3


def test_held_cli_is_byte_identical_and_prints_only_aggregates(monkeypatch, capfd, tmp_path):
    folder = tmp_path / "refs"
    folder.mkdir()
    examples = sorted((ROOT / "examples").glob("*.yaml"))
    assert len(examples) == 7
    for example in examples:
        shutil.copyfile(example, folder / example.name)
    (folder / "families.yaml").write_text("".join(f"{p.stem}: fixture\n" for p in examples))
    drop, sealed = tmp_path / "drop.jsonl", tmp_path / "sealed.json"
    args = ("--refs", "held", "--folders", str(folder), "--drop", str(drop), "--sealed", str(sealed))
    with monkeypatch.context() as legacy:
        legacy.setattr(C, "run", partial(C.run, compact=False))
        legacy_stdout = _run_cli(monkeypatch, capfd, 1, *args)
        legacy_drop, legacy_sealed = drop.read_bytes(), sealed.read_bytes()
    assert legacy_drop

    serial_stdout = _run_cli(monkeypatch, capfd, 1, *args)
    assert drop.read_bytes() == legacy_drop
    assert sealed.read_bytes() == legacy_sealed

    parallel_stdout = _run_cli(monkeypatch, capfd, 3, *args)
    assert drop.read_bytes() == legacy_drop
    assert sealed.read_bytes() == legacy_sealed
    assert parallel_stdout == serial_stdout == legacy_stdout
    header, *families, drop_line, sealed_line = parallel_stdout.splitlines()
    assert header == "held refs: 7 programs: 40"
    assert len(families) == 2
    for line in families:
        assert re.fullmatch(r"  generator family (buildings_structures|medieval_fantasy) +checked +20  dropped +\d+", line)
    assert drop_line == f"drop list: {drop} (not printed)"
    assert re.fullmatch(rf"sealed: {re.escape(str(sealed))} sha256 [a-f0-9]{{64}}", sealed_line)


def _h1_layout(tmp_path):
    folder = tmp_path / "refs"
    folder.mkdir()
    examples = sorted((ROOT / "examples").glob("*.yaml"))
    for example in examples:
        shutil.copyfile(example, folder / example.name)
    (folder / "difficulty.yaml").write_text("".join(f"{p.stem}: easy\n" for p in examples))
    (folder / "features.json").write_text("{}\n")
    return folder, examples


def test_held_folder_without_families_yaml_matches_labelled_run(monkeypatch, capfd, tmp_path):
    # D60b: targets/h1 has no families.yaml by design; drops and per_kind must not depend on it.
    folder, examples = _h1_layout(tmp_path)
    drop, sealed = tmp_path / "drop.jsonl", tmp_path / "sealed.json"
    args = ("--refs", "held", "--folders", str(folder), "--drop", str(drop), "--sealed", str(sealed))
    bare_stdout = _run_cli(monkeypatch, capfd, 1, *args)
    bare_drop, bare_sealed = drop.read_bytes(), json.loads(sealed.read_text())
    (folder / "families.yaml").write_text("".join(f"{p.stem}: fixture\n" for p in examples))
    labelled_stdout = _run_cli(monkeypatch, capfd, 1, *args)
    labelled_sealed = json.loads(sealed.read_text())
    assert drop.read_bytes() == bare_drop
    assert bare_sealed["per_kind"] == labelled_sealed["per_kind"]
    assert set(bare_sealed["nearest_hist_by_held_family"]) == {"refs:None"}
    assert set(labelled_sealed["nearest_hist_by_held_family"]) == {"refs:fixture"}
    assert bare_sealed["nearest_hist_by_held_family"]["refs:None"] == labelled_sealed["nearest_hist_by_held_family"]["refs:fixture"]
    assert bare_stdout.splitlines()[:-1] == labelled_stdout.splitlines()[:-1]


def test_held_folder_missing_or_without_props_exits(monkeypatch, capfd, tmp_path):
    drop, sealed = tmp_path / "drop.jsonl", tmp_path / "sealed.json"
    meta_only = tmp_path / "meta_only"
    meta_only.mkdir()
    (meta_only / "difficulty.yaml").write_text("x: easy\n")
    (meta_only / "families.yaml").write_text("x: fixture\n")
    for folder in (tmp_path / "missing", meta_only):
        args = ("--refs", "held", "--folders", str(folder), "--drop", str(drop), "--sealed", str(sealed))
        monkeypatch.setattr(sys, "argv", ["gen_contamination.py", *GEN, *args])
        with pytest.raises(SystemExit, match="held folder missing or empty"):
            C.main()
        assert not drop.exists()
