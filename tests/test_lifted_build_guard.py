"""D44(11): lifted_build refuses any PYTHONHASHSEED but 0, except --hashseed-probe ((v)), which needs a seed other than 0
and writes under out/ only. The guards run before any build."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(seed, *args):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"}
    if seed is not None:
        env["PYTHONHASHSEED"] = seed
    env.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT))
    return subprocess.run([sys.executable, "scripts/lifted_build.py", "--threads", "1", *args], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("seed, args, msg", [
    (None, ["--out", "out/_guard_test"], "run with PYTHONHASHSEED=0"),
    ("1", ["--out", "out/_guard_test"], "run with PYTHONHASHSEED=0"),
    ("0", ["--hashseed-probe", "--out", "out/_guard_test"], "other than 0"),
    (None, ["--hashseed-probe", "--out", "out/_guard_test"], "other than 0"),
    ("random", ["--hashseed-probe", "--out", "out/_guard_test"], "other than 0"),
    ("00", ["--hashseed-probe", "--out", "out/_guard_test"], "other than 0"),
    ("1", ["--hashseed-probe", "--out", "docs/m1_8/_guard_test"], "under out/ only"),
    ("1", ["--hashseed-probe", "--out", "out/../docs/_guard_test"], "under out/ only"),
])
def test_refusals(seed, args, msg):
    r = run(seed, *args, "no_such_prop")
    assert r.returncode != 0 and msg in r.stderr, r.stderr[-500:]
    assert not (ROOT / args[-1]).exists()
