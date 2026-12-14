"""D44(11)(vii): caps_recheck accepts the m1.8-gate reference as is and asks for CPU-4 re-timing when a union prop's
program changes or a new prop joins the top-6 sets, and for a raise when a CPU-16 call outgrows a cap."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import caps_recheck  # noqa: E402
from ref_compare import show  # noqa: E402

pytestmark = pytest.mark.skipif(
    subprocess.run(["git", "rev-parse", "-q", "--verify", "m1.8-gate^{tag}"], cwd=ROOT, capture_output=True).returncode,
    reason="needs the m1.8-gate tag")
CFG = {"refine": {"enum": {"max_seconds": {"tiny": 70, "small": 60, "medium": 90, "large": 90, "huge": 90}},
                  "final_max_seconds": {"tiny": 65, "small": 30, "medium": 40, "large": 30, "huge": 30}},
       "build": {"s_per_eval_cpu4": 0.33}}


def run(d, edit_rows=None, edit_sums=None):
    d.mkdir(exist_ok=True)
    rs = [json.loads(x) for x in show("m1.8-gate", "docs/m1_8/ref_cpu16/rows.jsonl").splitlines() if x.strip()]
    (d / "rows.jsonl").write_text("".join(json.dumps(edit_rows(r) if edit_rows else r) + "\n" for r in rs))
    sums = show("m1.8-gate", "docs/m1_8/ref_cpu16/SHA256SUMS")
    (d / "SHA256SUMS").write_text(edit_sums(sums) if edit_sums else sums)
    return caps_recheck.recheck(d, "m1.8-gate", "docs/m1_8/ref_cpu16", ROOT / "docs/m1_8/cpu4_union", CFG)


def test_ok_as_is(tmp_path):
    assert run(tmp_path)[0]


def test_changed_union_prog_needs_retiming(tmp_path):
    ok, lines = run(tmp_path, edit_sums=lambda s: "\n".join(("0" * 64 + x[64:]) if "progs/43_burger_s0" in x else x
                                                           for x in s.splitlines()) + "\n")
    assert not ok and "43_burger s0" in lines[-2]


def test_new_top6_member_needs_retiming_and_slow_call_needs_raise(tmp_path):
    def slow(r):
        if r["name"] == "05_throne":
            r["final_calls"] = [{"budget": "tiny", "seconds": 40.0, "evals": 1, "checks": 1}]
        return r
    ok, lines = run(tmp_path, edit_rows=slow)
    assert not ok and "05_throne s0" in lines[-2] and "final_max_seconds.tiny" in lines[-2]
