"""D43 pre-gate helpers (scripts/pregate_common.py): rebuild3 selection and program byte-identity."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pregate_common import rebuild3_names, same_prog  # noqa: E402


def rows(**seconds_by_name):
    tiers = {"43_burger": 1, "a1": 1, "b1": 1, "c2": 2, "d3": 3}
    return {n: {"tier": tiers[n], "seconds": s} for n, s in seconds_by_name.items()}


def test_rebuild3_is_slowest_t12_burger_fastest_t1():
    assert rebuild3_names(rows(**{"43_burger": 200, "a1": 50, "b1": 90, "c2": 400, "d3": 900})) == ["c2", "43_burger", "a1"]


def test_rebuild3_still_three_when_the_burger_is_slowest():
    got = rebuild3_names(rows(**{"43_burger": 500, "a1": 50, "b1": 90, "c2": 400, "d3": 900}))
    assert got == ["c2", "43_burger", "a1"] and len(set(got)) == 3


def test_rebuild3_fastest_t1_is_never_a_duplicate():
    got = rebuild3_names(rows(**{"43_burger": 10, "a1": 50, "b1": 90, "c2": 400, "d3": 900}))
    assert got == ["c2", "43_burger", "a1"]


def test_same_prog_ignores_line_endings(tmp_path):
    a, b, c = tmp_path / "a.yaml", tmp_path / "b.yaml", tmp_path / "c.yaml"
    a.write_bytes(b"parts:\n- x\n")
    b.write_bytes(b"parts:\r\n- x\r\n")
    c.write_bytes(b"parts:\n- y\n")
    assert same_prog(a, b) and not same_prog(a, c) and not same_prog(a, tmp_path / "missing.yaml")


def _pregate(*args):
    import os
    import subprocess
    root = Path(__file__).resolve().parents[1]
    return subprocess.run([sys.executable, str(root / "scripts" / "pregate.py"), *args], cwd=root, capture_output=True,
                          text=True, env=dict(os.environ, PYTHONPATH=str(root)))


def test_pregate_enforces_the_host_split():
    import platform
    if platform.system() == "Windows":
        r = _pregate("--idle", "yes", "--steps", "examples_cpu4")
        assert r.returncode and "CPU-4 steps run in WSL" in r.stderr
    else:
        r = _pregate("--idle", "yes", "--steps", "gate45")
        assert r.returncode and "gate steps run on the Windows gate machine" in r.stderr


def test_pregate_gate_device_threads_are_fixed():
    import platform
    if platform.system() != "Windows":
        return  # the thread rule is checked where gate steps may run
    r = _pregate("--idle", "yes", "--steps", "gate45", "--threads", "8")
    assert r.returncode and "16 threads" in r.stderr
