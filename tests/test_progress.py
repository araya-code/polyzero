"""scripts/ops/progress.py: the watcher's verdicts, and it never looks into targets/ (held-out)."""
import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("progress", ROOT / "scripts/ops/progress.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def test_verdicts():
    now = 100_000.0
    assert P.verdict(now - 60, 0, 0, now)[0] == "ACTIVE"
    assert P.verdict(now - 900, 0, 0, now)[0] == "QUIET"
    assert P.verdict(now - 4000, 0, 0, now)[0] == "STALLED"
    assert P.verdict(now - 4000, 50, 0, now) == ("ACTIVE", now)  # a long run: no new files, but CPU used
    assert P.verdict(now - 4000, 0, now - 600, now)[0] == "QUIET"  # it was computing at the last check


def test_newest_skips_targets(tmp_path):
    for name, t in (("a.py", 1000), ("targets/h1/x", 9000), (".git/y", 8000)):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
        os.utime(p, (t, t))
    assert P.newest(tmp_path) == (1000.0, "a.py")
