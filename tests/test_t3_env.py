"""T3 Code worktrees must never contain the held-out targets. T3 falls back to a full checkout when t3.json is invalid."""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_t3_worktrees_are_sparse_and_run_the_preflight():
    cfg = json.loads((ROOT / "t3.json").read_text())
    assert cfg["worktreeSparsePatternsPath"] == ".t3/sparse-checkout"
    assert (ROOT / ".t3/sparse-checkout").read_text().splitlines() == ["/*", "!/targets/h1/", "!/targets/h2/"]
    setup = [s for s in cfg["scripts"] if s.get("runOnWorktreeCreate")]
    assert [(s["command"], s["async"]) for s in setup] == [("bash scripts/ops/t3_preflight.sh", False)]


def _preflight(cwd, home):
    return subprocess.run(["bash", str(ROOT / "scripts/ops/t3_preflight.sh")], cwd=cwd, capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "HOME": str(home)})


def test_preflight_repairs_a_full_checkout_and_never_touches_other_repos(tmp_path):
    def repo(path):
        for d in ("targets/h1", "targets/h2", "targets/dev", "native/target/release"):
            (path / d).mkdir(parents=True)
            (path / d / ("libpz_native.so" if "native" in d else "x")).write_text("x")
        for cmd in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
            subprocess.run(["git", *cmd], cwd=path, check=True)

    worker, other = tmp_path / ".t3/worktrees/p/w", tmp_path / "other"
    repo(worker)
    repo(other)
    r = _preflight(worker, tmp_path)
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr
    assert not (worker / "targets/h1").exists() and not (worker / "targets/h2").exists()
    assert (worker / "targets/dev/x").exists()
    assert _preflight(other, tmp_path).returncode == 2 and (other / "targets/h1/x").exists()
    # An untracked held-out file cannot be repaired away: refuse.
    (worker / "targets/h1").mkdir()
    (worker / "targets/h1/y").write_text("x")
    assert _preflight(worker, tmp_path).returncode == 4
