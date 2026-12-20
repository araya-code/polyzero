"""Exactness and held-output isolation for parallel contamination rendering."""
import json
import pickle
import re
import shutil
import sys
from argparse import Namespace
from pathlib import Path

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
    serial_stdout = _run_cli(monkeypatch, capfd, 1, "--refs", "seen", "--out", str(out))
    serial = out.read_bytes()
    assert len(json.loads(serial)["rows"]) == 40

    parallel_stdout = _run_cli(monkeypatch, capfd, 3, "--refs", "seen", "--out", str(out))
    assert out.read_bytes() == serial
    assert _without_timings(parallel_stdout) == _without_timings(serial_stdout)


def test_run_is_byte_identical(capfd):
    ctx = C.Ctx(C.load_config())
    refs = C.load_refs(ctx, "seen", [])
    ids = C.program_ids(Namespace(programs=None, gen=GEN[1::2]))
    serial_progs, *serial_result = C.run(ctx, ids, refs, 0.03)
    serial_stdout = capfd.readouterr().out
    assert serial_result[-1] > 0

    parallel_progs, *parallel_result = C.run(ctx, ids, refs, 0.03, workers=3)
    assert pickle.dumps(parallel_result, protocol=5) == pickle.dumps(serial_result, protocol=5)
    assert len(parallel_progs) == len(serial_progs) == 40
    # Serialize each item independently so references shared across items do not affect the comparison.
    for serial, parallel in zip(serial_progs, parallel_progs):
        assert pickle.dumps(parallel, protocol=5) == pickle.dumps(serial, protocol=5)
    assert _without_timings(capfd.readouterr().out) == _without_timings(serial_stdout)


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

    serial_stdout = _run_cli(monkeypatch, capfd, 1, *args)
    serial_drop, serial_sealed = drop.read_bytes(), sealed.read_bytes()
    assert serial_drop

    parallel_stdout = _run_cli(monkeypatch, capfd, 3, *args)
    assert drop.read_bytes() == serial_drop
    assert sealed.read_bytes() == serial_sealed
    assert parallel_stdout == serial_stdout
    header, *families, drop_line, sealed_line = parallel_stdout.splitlines()
    assert header == "held refs: 7 programs: 40"
    assert len(families) == 2
    for line in families:
        assert re.fullmatch(r"  generator family (buildings_structures|medieval_fantasy) +checked +20  dropped +\d+", line)
    assert drop_line == f"drop list: {drop} (not printed)"
    assert re.fullmatch(rf"sealed: {re.escape(str(sealed))} sha256 [a-f0-9]{{64}}", sealed_line)
