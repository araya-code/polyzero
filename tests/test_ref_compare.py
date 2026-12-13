"""D44(11): scripts/ref_compare.py accepts a C1b rebuild of the reference (rows without snap ties identical; tie rows
recorded; the tank reproduces the old IoU; cross_os ok; bar OK) and stops on anything else."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ref_compare  # noqa: E402

pytestmark = pytest.mark.skipif(
    subprocess.run(["git", "rev-parse", "-q", "--verify", "m1.8-gate^{tag}"], cwd=ROOT, capture_output=True).returncode,
    reason="needs the m1.8-gate tag")
CHECKS = ["rows", "calm", "tied", "tank", "cross_os", "bar", "guard"]


def stage(d, edit=None, ties=None):
    """{check: ok} for a copy of the m1.8-gate reference with snap_ties added (ties: {name: count}), after edit(d)."""
    d.mkdir(exist_ok=True)
    for f in ("SHA256SUMS", "rows.jsonl", "meta.json", "bar.txt"):
        (d / f).write_text(ref_compare.show("m1.8-gate", f"docs/m1_8/ref_cpu16/{f}"))
    _rows(d, lambda r: dict(r, snap_ties=(ties or {}).get(r["name"], 0)))
    if edit:
        edit(d)
    return dict(zip(CHECKS, (ok for ok, _ in ref_compare.compare(d, "m1.8-gate", "docs/m1_8/ref_cpu16"))))


def _rows(d, fn):
    rs = [json.loads(line) for line in (d / "rows.jsonl").read_text().splitlines() if line.strip()]
    (d / "rows.jsonl").write_text("".join(json.dumps(fn(r)) + "\n" for r in rs))


def _prog(d, name):
    lines = (d / "SHA256SUMS").read_text().splitlines()
    (d / "SHA256SUMS").write_text("\n".join(("0" * 64 + line[64:]) if f"progs/{name}_s0.yaml" in line else line
                                            for line in lines) + "\n")



def test_identical_passes_all_but_the_wall_guard(tmp_path):
    got = stage(tmp_path)
    assert all(got[k] for k in CHECKS if k != "guard")  # the old reference's burger is > 400 s (the reason for C1)


def test_a_row_without_ties_must_be_identical(tmp_path):
    assert not stage(tmp_path, lambda d: _prog(d, "05_throne"))["calm"]
    assert not stage(tmp_path, lambda d: _rows(d, lambda r: dict(r, evals=r["evals"] + 1) if r["name"] == "05_throne" else r))["calm"]


def test_a_tie_row_may_change_its_program_but_not_reach(tmp_path):
    got = stage(tmp_path, lambda d: (_prog(d, "05_throne"),
                                     _rows(d, lambda r: dict(r, iou=r["iou"] - 0.001) if r["name"] == "05_throne" else r)),
                ties={"05_throne": 2})
    assert got["calm"] and got["tied"]
    got = stage(tmp_path / "b", lambda d: _rows(d, lambda r: dict(r, reach=not r["reach"]) if r["name"] == "05_throne" else r),
                ties={"05_throne": 1})
    assert not got["tied"]


def test_the_tank_must_reproduce_and_rows_need_snap_ties(tmp_path):
    assert not stage(tmp_path, lambda d: _rows(d, lambda r: dict(r, iou=0.9596) if r["name"] == "20_tank" else r),
                     ties={"20_tank": 7})["tank"]
    assert not stage(tmp_path / "b", lambda d: _rows(d, lambda r: {k: v for k, v in r.items() if k != "snap_ties"}))["rows"]


def test_cross_os_and_bar_must_pass(tmp_path):
    def fail_xo(d):
        m = json.loads((d / "meta.json").read_text())
        m["cross_os"]["ok"] = False
        (d / "meta.json").write_text(json.dumps(m))
    assert not stage(tmp_path, fail_xo)["cross_os"]
    assert not stage(tmp_path / "b", lambda d: (d / "bar.txt").write_text("REFERENCE FAILED\n"))["bar"]


def test_wall_guard_passes_when_fast(tmp_path):
    assert stage(tmp_path, lambda d: _rows(d, lambda r: dict(r, wall=min(r["wall"], 300.0))))["guard"]
