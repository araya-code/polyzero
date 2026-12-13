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


def _on_gate_host():
    import platform
    return platform.system() == "Linux" and "microsoft" not in platform.release().lower()


def test_pregate_timing_steps_only_on_the_native_linux_gate_host():
    """D44: every timing step (gate and CPU-4) runs on native Linux; elsewhere it is refused before anything runs."""
    for step in ("gate45", "examples_cpu4"):
        r = _pregate("--idle", "yes", "--steps", step)
        assert r.returncode
        if _on_gate_host():
            assert "native Linux gate host" not in r.stderr  # refused later (tag / clean tree), not for the host
        else:
            assert "native Linux gate host" in r.stderr


def test_pregate_has_no_wsl_steps():
    r = _pregate("--steps", "examples_wsl16")
    assert r.returncode and "invalid choice" in r.stderr


def test_pregate_gate_device_threads_are_fixed():
    if not _on_gate_host():
        return  # the thread rule is checked where gate steps may run
    r = _pregate("--idle", "yes", "--steps", "gate45", "--threads", "8")
    assert r.returncode and "16 threads" in r.stderr


def _check(tmp_path, ref):
    import subprocess
    root = Path(__file__).resolve().parents[1]
    return subprocess.run([sys.executable, str(root / "scripts" / "pregate_check.py"), str(tmp_path / "out"), "--ref", str(ref),
                           "--tag", "no-such-tag-xyz"], cwd=root, capture_output=True, text=True)


def _ref(tmp_path, tamper=False, meta=None):
    import hashlib
    import json
    ref = tmp_path / "ref"
    (ref / "progs").mkdir(parents=True)
    (ref / "progs" / "a_s0.yaml").write_bytes(b"parts: []\n")
    (ref / "bar.txt").write_text("REFERENCE OK\n")
    files = ["progs/a_s0.yaml", "bar.txt"]
    if meta is not None:
        (ref / "meta.json").write_text(json.dumps(meta))
        files.append("meta.json")
    (ref / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((ref / f).read_bytes()).hexdigest()}  {f}\n" for f in files))
    if tamper:
        (ref / "progs" / "a_s0.yaml").write_bytes(b"parts: [x]\n")
    return ref


def test_check_verifies_reference_sums(tmp_path):
    r = _check(tmp_path, _ref(tmp_path))
    assert "ok    SHA256SUMS verified (2 files)" in r.stdout, r.stdout + r.stderr
    assert "FAIL  reference built in one environment" in r.stdout  # no meta.json


def test_check_fails_on_tampered_reference_and_missing_outputs(tmp_path):
    r = _check(tmp_path, _ref(tmp_path, tamper=True))
    assert r.returncode == 1 and "FAIL  SHA256SUMS verified" in r.stdout and "progs/a_s0.yaml" in r.stdout
    assert "FAIL  all 45 built (0)" in r.stdout and "NOT READY" in r.stdout


LINUX16 = "# python 3.14.4  torch 2.14.1+rocm7.2 threads 16 cuda False  Linux-7.0.0-48-generic-x86_64-with-glibc2.43  commit 19f7118d93"


def test_check_wants_a_native_linux_reference_and_cross_os_identity(tmp_path):
    """D44: reference env = one native Linux CPU-16 env (its torch fixes the gate's); 3(b1) = meta.cross_os all identical."""
    good = {"env": [LINUX16], "cross_os": {"against": "w", "n_cmp": 53, "n_identical": 53, "mismatches": []}}
    r = _check(tmp_path, _ref(tmp_path, meta=good))
    assert "ok    reference built in one environment, native Linux CPU-16" in r.stdout, r.stdout + r.stderr
    assert "ok    53/53 overlapping rows identical" in r.stdout


def test_check_fails_wsl_or_two_envs_or_cross_os_mismatch(tmp_path):
    wsl = LINUX16.replace("generic", "microsoft-standard-WSL2")
    bad = {"env": [LINUX16, wsl], "cross_os": {"against": "w", "n_cmp": 2, "n_identical": 1,
                                                  "mismatches": [{"name": "x", "seed": 0}]}}
    r = _check(tmp_path, _ref(tmp_path, meta=bad))
    assert "FAIL  reference built in one environment" in r.stdout and "FAIL  1/2 overlapping rows identical" in r.stdout


def test_ref_build_cross_os_compares_bytes_evals_parts_iou(tmp_path):
    import json
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("ref_build", root / "scripts" / "ref_build.py")
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    old, new = tmp_path / "old", tmp_path / "new"
    for d in (old / "m1v2", new):
        (d / "progs").mkdir(parents=True)
    rows = {("a", 0): {"evals": 5, "parts": 2, "iou": 0.9}, ("b", 0): {"evals": 7, "parts": 3, "iou": 0.8},
            ("c", 0): {"evals": 1, "parts": 1, "iou": 0.5}}
    (old / "m1v2" / "rows.jsonl").write_text("".join(json.dumps({"name": n, "seed": s, **r}) + "\n"
                                                    for (n, s), r in rows.items() if n != "c"))
    (old / "m1v2" / "progs" / "a_s0.yaml").write_bytes(b"x\r\ny\r\n")  # Windows CRLF, same program
    (old / "m1v2" / "progs" / "b_s0.yaml").write_bytes(b"x\n")
    (new / "progs" / "a_s0.yaml").write_bytes(b"x\ny\n")
    (new / "progs" / "b_s0.yaml").write_bytes(b"z\n")

    class A:
        m1v2, examples = str(new), str(tmp_path / "none")
    got = rb.cross_os(old, rows, A)
    assert got["n_cmp"] == 2 and got["n_identical"] == 1
    assert [x["name"] for x in got["mismatches"]] == ["b"] and got["mismatches"][0]["same_prog"] is False
