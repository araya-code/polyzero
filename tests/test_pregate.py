"""D43 pre-gate helpers (scripts/pregate_common.py): rebuild3 selection and program byte-identity."""
import sys
from pathlib import Path

import pytest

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


LINUX16 = ("# python 3.14.4  torch 2.14.1+rocm7.2 threads 16 cuda False  Linux-7.0.0-48-generic-x86_64-with-glibc2.43  hashseed 0"
           "  commit 19f7118d93")


def test_check_wants_a_native_linux_reference_and_cross_os_identity(tmp_path):
    """D44: reference env = one native Linux CPU-16 env (its torch fixes the gate's); 3(b1) = the D44(8) rule on meta.cross_os."""
    good = {"env": [LINUX16], "cross_os": _xo()}
    r = _check(tmp_path, _ref(tmp_path, meta=good))
    assert "ok    reference built in one environment, native Linux CPU-16" in r.stdout, r.stdout + r.stderr
    assert "ok    3(b1) D44(8) rule holds: []" in r.stdout and "50/53 identical" in r.stdout


def test_check_fails_wsl_or_two_envs_or_cross_os_mismatch(tmp_path):
    wsl = LINUX16.replace("generic", "microsoft-standard-WSL2")
    bad = {"env": [LINUX16, wsl], "cross_os": _xo(mean_d=0.004)}
    r = _check(tmp_path, _ref(tmp_path, meta=bad))
    assert "FAIL  reference built in one environment" in r.stdout and "FAIL  3(b1) D44(8) rule holds" in r.stdout


def _load_ref_build():
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("ref_build", root / "scripts" / "ref_build.py")
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    return rb


def test_ref_build_cross_os_fills_rule_fields(tmp_path):
    """D44(8): bytes/evals/parts/IoU compared; mismatches get d, reach, identified (identify mocked), first_stage."""
    import json
    rb = _load_ref_build()
    old, new = tmp_path / "old", tmp_path / "new"
    for d in (old / "m1v2", new):
        (d / "progs").mkdir(parents=True)
    st = lambda e: [{"stage": "start", "evals": 1}, {"stage": "refine", "evals": e}]
    win = {("a", 0): {"evals": 5, "parts": 2, "iou": 0.9, "stages": st(4)}, ("b", 0): {"evals": 7, "parts": 3, "iou": 0.86, "stages": st(6)}}
    lin = {("a", 0): {"evals": 5, "parts": 2, "iou": 0.9, "stages": st(4)}, ("b", 0): {"evals": 6, "parts": 3, "iou": 0.84, "stages": st(5)},
           ("c", 0): {"evals": 1, "parts": 1, "iou": 0.5}}
    (old / "m1v2" / "rows.jsonl").write_text("".join(json.dumps({"name": n, "seed": s, **r}) + "\n" for (n, s), r in win.items()))
    (old / "m1v2" / "progs" / "a_s0.yaml").write_bytes(b"x\r\ny\r\n")  # Windows CRLF, same program
    (old / "m1v2" / "progs" / "b_s0.yaml").write_bytes(b"x\n")
    (new / "progs" / "a_s0.yaml").write_bytes(b"x\ny\n")
    (new / "progs" / "b_s0.yaml").write_bytes(b"z\n")

    class A:
        m1v2, examples = str(new), str(tmp_path / "none")
    got = rb.cross_os(old, lin, A, 0.85, identify_fn=lambda name, path: True)
    assert got["n_cross"] == got["n_cmp"] == 2 and got["n_identical"] == 1 and got["rule"] == "D44(8)"
    m = got["mismatches"][0]
    assert m["name"] == "b" and m["same_prog"] is False and m["d"] == -0.02 and m["first_stage"] == "refine"
    assert (m["reach_w"], m["reach_l"], m["id_w"], m["id_l"]) == (True, False, True, True)
    assert got["ok"] is False  # the reach flip fails the rule


def _xo(**over):
    """A 13 Dec-shaped cross_os that passes D44(8)."""
    mm = [{"set": "m1v2", "name": "g", "seed": 0, "d": -0.0126, "reach_w": True, "reach_l": True, "id_w": True, "id_l": True},
          {"set": "m1v2", "name": "bed", "seed": 0, "d": 0.016, "reach_w": False, "reach_l": False, "id_w": True, "id_l": True},
          {"set": "examples", "name": "well", "seed": 1, "d": 0.001, "reach_w": True, "reach_l": True,
           "below_floor_w": False, "below_floor_l": False}]
    xo = {"n_cross": 53, "n_cmp": 53, "n_identical": 50, "mean_d": 0.0003, "mismatches": mm}
    xo.update(over)
    return xo


def test_xo_rule_passes_the_13_dec_shape():
    from pregate_common import xo_problems
    assert xo_problems(_xo()) == []


@pytest.mark.parametrize("field,value,why", [
    ("reach_l", False, "reach"), ("id_l", False, "identified"), ("d", -0.021, "|dIoU|")])
def test_xo_rule_fails_on_a_flip_or_a_big_delta(field, value, why):
    from pregate_common import xo_problems
    xo = _xo()
    xo["mismatches"][0][field] = value
    assert any(why in p for p in xo_problems(xo))


def test_xo_rule_fails_on_floor_flip_mean_shift_and_counts():
    from pregate_common import xo_problems
    xo = _xo()
    xo["mismatches"][2]["below_floor_l"] = True
    assert any("below_floor" in p for p in xo_problems(xo))
    assert any("mean" in p for p in xo_problems(_xo(mean_d=0.003)))
    assert any("(i)" in p for p in xo_problems(_xo(n_cmp=0)))
    assert any("(i)" in p for p in xo_problems(_xo(n_cmp=52)))


def test_gate45_fail_fast_order_and_trigger():
    from pregate_common import first_three, over_trigger
    ref = [{"name": n, "seed": 0, "tier": t, "wall": w} for n, t, w in
           [("burger", 1, 444.9), ("dish", 2, 348.9), ("candel", 2, 323.1), ("big3", 3, 900), ("cauldron", 2, 277.5)]]
    first = first_three(ref)
    assert first == ["burger", "dish", "candel"]  # tier 3 never counts
    ok = {"burger": {"seconds": 450.0}, "dish": {"seconds": 300}, "candel": {"seconds": 320}}
    assert over_trigger(ok, first) == {}
    assert over_trigger({**ok, "burger": {"seconds": 450.2}}, first) == {"burger": 450.2}
    assert over_trigger({"burger": {"seconds": 400}, "dish": {"seconds": 300}}, first) == {"candel": None}  # missing row stops


def test_cap_changes_allow_only_raised_cap_keys():
    """D44(9): the tag may raise stage-E / final caps and build.s_per_eval_cpu4 vs the reference commit, nothing else."""
    from pregate_common import cap_changes
    ref = {"build": {"s_per_eval_cpu4": 0.17, "clock_factor": 2.0, "evals": {"tiny": 4000}},
           "refine": {"final_max_seconds": {"tiny": 15}, "enum": {"max_seconds": {"tiny": 30}}}}
    tag = {"build": {"s_per_eval_cpu4": 0.33, "clock_factor": 2.0, "evals": {"tiny": 4000}},
           "refine": {"final_max_seconds": {"tiny": 65}, "enum": {"max_seconds": {"tiny": 70}}}}
    keys, bad = cap_changes(ref, tag)
    assert keys == ["build.s_per_eval_cpu4", "refine.enum.max_seconds.tiny", "refine.final_max_seconds.tiny"] and bad == []
    lowered = {**tag, "build": {**tag["build"], "s_per_eval_cpu4": 0.1}}
    assert cap_changes(ref, lowered)[1] == ["build.s_per_eval_cpu4"]
    other = {**tag, "build": {**tag["build"], "clock_factor": 3.0}}
    assert cap_changes(ref, other)[1] == ["build.clock_factor"]
    budget = {**tag, "build": {**tag["build"], "evals": {"tiny": 5000}}}
    assert cap_changes(ref, budget)[1] == ["build.evals.tiny"]


def test_check_fails_a_reference_without_the_pinned_hash_seed(tmp_path):
    """D44(11): the reference env must record PYTHONHASHSEED=0."""
    r = _check(tmp_path, _ref(tmp_path, meta={"env": [LINUX16.replace("hashseed 0", "hashseed random")], "cross_os": _xo()}))
    assert "FAIL  reference built in one environment" in r.stdout, r.stdout + r.stderr
