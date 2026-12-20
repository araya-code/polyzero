"""Candidate checkpoints preserve the rows and all data derived from them (R9/R11)."""
import hashlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "scripts"))

import build_dataset_v0 as B  # noqa: E402
from polyzero import gen  # noqa: E402

PROGRESS = "candidates.progress.json"
BUILDER = "scripts/build_dataset_v0.py"


def _args(out):
    return ["candidates", "--out", str(out), "--kinds", "potion_bottle", "shield", "--allow-missing",
            "--train", "24", "--held", "0", "--over", "1", "--plain-probe", "4", "--workers", "2"]


def _snapshot(out):
    names = ("candidates.jsonl", "canaries.jsonl", "candidates_meta.json", PROGRESS)
    return {name: (out / name).read_bytes() for name in names if (out / name).exists()}


def _assert_matches(fresh, resumed, *, fixed_clock=True):
    for name in B.CANDIDATE_FILES:
        assert (resumed / name).read_bytes() == (fresh / name).read_bytes()
    meta = json.loads((resumed / "candidates_meta.json").read_bytes())
    provenance = meta.pop("resumed")
    expected = (fresh / "candidates_meta.json").read_bytes()
    if fixed_clock:
        assert json.dumps(meta, indent=1, sort_keys=True).encode() == expected
    else:
        expected = json.loads(expected)
        assert meta.pop("wall_s") >= 0 and expected.pop("wall_s") >= 0
        assert meta == expected
    assert B._completed_candidates(resumed)["code_sha256"] == B._code_shas()
    return provenance


class Interrupted(Exception):
    pass


def _fixture_evaluate(job):
    k, b, p, s = job[:4]
    identity = f"{k}:{b}:{p}:{s}"
    row = dict(kind=k, budget=b, preset=p, seed=s, ok=True)
    if len(job) == 6:
        corruption = job[5]
        return dict(row, ok=False, corrupt=corruption, reason=f"gate:{corruption}", raw_hash=f"{identity}:{corruption}")
    if p == "hard" and s < B.CANARY_OFFSET:
        # A capped shortfall contributes natural failures to the canaries.
        return dict(row, ok=False, reason="gate:fixture", raw_hash=identity)
    return dict(row, hash=identity)


@pytest.fixture
def small_build(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setattr(B, "time", SimpleNamespace(time=lambda: 100.0))
    kinds = {k: ("medieval", ["tiny"]) for k in ("potion_bottle", "shield")}
    monkeypatch.setattr(B, "kinds_v1", lambda: (kinds, {}))
    monkeypatch.setattr(gen, "registry", lambda: kinds)

    class Pool:
        def __init__(self, workers, **kwargs):
            assert workers == 2

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    monkeypatch.setattr(B.mp, "get_context", lambda _: SimpleNamespace(Pool=Pool))

    monkeypatch.setattr(B, "evaluate_batch", lambda pool, jobs: [_fixture_evaluate(job) for job in jobs])
    calls = []
    stream = B.stream

    def track(pool, cell, *args, **kwargs):
        calls.append(cell)
        return stream(pool, cell, *args, **kwargs)

    monkeypatch.setattr(B, "stream", track)
    fresh = tmp_path / "fresh"
    partial = tmp_path / "partial"
    B.main(_args(fresh))
    cells = calls[:]
    calls.clear()

    def interrupt_after(n):
        def stop(pool, cell, *args, **kwargs):
            if len(calls) == n:
                raise Interrupted
            return track(pool, cell, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(B, "stream", stop)
            with pytest.raises(Interrupted):
                B.main(_args(partial))
        assert calls == cells[:n]
        calls.clear()

    return SimpleNamespace(fresh=fresh, partial=partial, calls=calls, cells=cells, interrupt_after=interrupt_after)


@pytest.mark.parametrize("source", ["progress", "legacy"])
def test_resume_reuses_complete_cells_with_identical_outputs(small_build, source):
    run = small_build
    run.interrupt_after(3)
    partial_hash = B.sha(run.partial / "candidates.jsonl")
    base = "HEAD"
    resume = ["--resume"]
    if source == "legacy":
        (run.partial / PROGRESS).unlink()
        resume += ["--resume-base-commit", base]
    B.main([*_args(run.partial), *resume])
    kept = 2 if source == "legacy" else 3
    assert run.calls == run.cells[kept:]
    resumed = _assert_matches(run.fresh, run.partial)
    assert resumed["cells_kept"] == kept
    assert resumed["partial_sha256"] == partial_hash
    current = B.sha(ROOT / BUILDER)
    assert resumed["build_script_sha256"]["resume"] == current
    if source == "legacy":
        commit = subprocess.check_output(["git", "rev-parse", base], cwd=ROOT, text=True).strip()
        assert resumed["base_commit"] == commit
        old = subprocess.check_output(["git", "show", f"{commit}:{BUILDER}"], cwd=ROOT)
        assert resumed["build_script_sha256"]["start"] == hashlib.sha256(old).hexdigest()
    else:
        assert resumed["progress"] == PROGRESS
        assert resumed["build_script_sha256"]["start"] == current


@pytest.mark.parametrize("source", ["legacy", "truncated_checkpoint", "uncommitted_tail"])
def test_resume_recomputes_a_truncated_last_cell(small_build, source):
    run = small_build
    run.interrupt_after(2 if source == "uncommitted_tail" else 3)
    path = run.partial / "candidates.jsonl"
    fresh_rows = (run.fresh / path.name).read_bytes()
    progress = json.loads((run.fresh / PROGRESS).read_bytes())
    end = progress["prefixes"][3][0] - 5
    path.write_bytes(fresh_rows[:end])
    resume = ["--resume"]
    if source == "legacy":
        (run.partial / PROGRESS).unlink()
        resume += ["--resume-base-commit", "HEAD"]
    B.main([*_args(run.partial), *resume])
    assert run.calls == run.cells[2:]
    assert _assert_matches(run.fresh, run.partial)["cells_kept"] == 2


def test_resume_refuses_changed_arguments(small_build):
    run = small_build
    run.interrupt_after(2)
    saved = _snapshot(run.partial)
    with pytest.raises(SystemExit, match="arguments differ"):
        B.main([*_args(run.partial), "--resume", "--train", "30"])
    assert _snapshot(run.partial) == saved
    assert run.calls == []


@pytest.mark.parametrize("source", ["progress", "legacy"])
def test_resume_refuses_changed_kernel_file(small_build, source, tmp_path, monkeypatch):
    run = small_build
    run.interrupt_after(2)
    resume = ["--resume"]
    if source == "legacy":
        (run.partial / PROGRESS).unlink()
        resume += ["--resume-base-commit", "HEAD"]
    saved = _snapshot(run.partial)
    kernel = ROOT / "polyzero/kernel/build.py"
    changed = tmp_path / "build.py"
    changed.write_bytes(kernel.read_bytes() + b"\n# changed after interruption\n")
    sha = B.sha
    monkeypatch.setattr(B, "sha", lambda path: sha(changed if path == kernel else path))
    with pytest.raises(SystemExit, match="code sha256 differs.*polyzero/kernel/build.py"):
        B.main([*_args(run.partial), *resume])
    assert _snapshot(run.partial) == saved
    assert run.calls == []


@pytest.mark.parametrize("legacy", [False, True])
def test_resume_rechecks_quotas_after_the_plain_probe(small_build, monkeypatch, legacy):
    run = small_build
    run.interrupt_after(4 if legacy else 2)
    resume = ["--resume"]
    if legacy:
        (run.partial / PROGRESS).unlink()
        resume += ["--resume-base-commit", "HEAD"]
    saved = _snapshot(run.partial)
    batch = B.evaluate_batch

    def changed_probe(pool, jobs):
        rows = batch(pool, jobs)
        for row in rows:
            if row["preset"] == "plain" and (legacy or row["kind"] == "shield"):
                row["hash"] = "one unique plain shape"
        return rows

    monkeypatch.setattr(B, "evaluate_batch", changed_probe)
    with pytest.raises(SystemExit, match="quota or cell"):
        B.main([*_args(run.partial), *resume])
    assert _snapshot(run.partial) == saved
    assert run.calls == []


def test_resume_refuses_corrupt_committed_bytes(small_build):
    run = small_build
    run.interrupt_after(2)
    path = run.partial / "candidates.jsonl"
    path.write_bytes(path.read_bytes().replace(b"gate:fixture", b"gate:altered", 1))
    saved = _snapshot(run.partial)
    with pytest.raises(SystemExit, match="prefix sha256"):
        B.main([*_args(run.partial), "--resume"])
    assert _snapshot(run.partial) == saved
    assert run.calls == []


def test_resume_allows_only_the_builder_sha_to_change(small_build):
    run = small_build
    run.interrupt_after(2)
    path = run.partial / PROGRESS
    progress = json.loads(path.read_bytes())
    old = hashlib.sha256(b"previous builder").hexdigest()
    progress["code_sha256"][BUILDER] = old
    path.write_text(json.dumps(progress))
    B.main([*_args(run.partial), "--resume"])
    resumed = _assert_matches(run.fresh, run.partial)
    assert resumed["build_script_sha256"] == {"start": old, "resume": B.sha(ROOT / BUILDER)}


def test_resume_after_the_last_cell_removes_uncommitted_tail(small_build, monkeypatch):
    run = small_build
    args = _args(run.partial)

    def interrupted_canaries(*args):
        raise Interrupted

    with monkeypatch.context() as patch:
        patch.setattr(B, "family_canaries", interrupted_canaries)
        with pytest.raises(Interrupted):
            B.main(args)
    run.calls.clear()
    with (run.partial / "candidates.jsonl").open("ab") as fh:
        fh.write(b'{"torn row"')
    B.main([*args, "--resume"])
    assert run.calls == []
    assert _assert_matches(run.fresh, run.partial)["cells_kept"] == len(run.cells)


def test_candidates_resume_with_spawn_workers_after_sigkill(tmp_path):
    fresh = tmp_path / "fresh"
    partial = tmp_path / "partial"
    env = dict(os.environ, PYTHONHASHSEED="0", CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join((str(Path(B.__file__).parent), str(ROOT))))
    command = [sys.executable, str(Path(__file__).resolve())]
    with subprocess.Popen([*command, *_args(partial)], cwd=ROOT, env=dict(env, POLYZERO_TEST_PAUSE_AFTER_CELL="2"),
                          start_new_session=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
        try:
            for line in process.stdout:
                if line.startswith("cells 2/"):
                    break
            else:
                pytest.fail("candidates exited before the second checkpoint")
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
        assert process.wait() == -signal.SIGKILL
    progress = json.loads((partial / PROGRESS).read_bytes())
    kept = len(progress["prefixes"]) - 1
    assert kept == 2 < len(progress["plan"]["cells"])
    subprocess.run([*command, *_args(partial), "--resume"], cwd=ROOT, env=env, check=True, timeout=600)
    subprocess.run([*command, *_args(fresh)], cwd=ROOT, env=env, check=True, timeout=600)
    assert _assert_matches(fresh, partial, fixed_clock=False)["cells_kept"] == kept


# The parent and spawn workers share deterministic Judge results. The CLI, pool, streams,
# canary selection, checkpoint writes and SIGKILL all run through their usual paths.
if __name__ in ("__main__", "__mp_main__"):
    B.evaluate = _fixture_evaluate
if __name__ == "__main__":
    pause_after = os.environ.get("POLYZERO_TEST_PAUSE_AFTER_CELL")
    if pause_after:
        def pause_after_checkpoint(message, *args, **kwargs):
            print(message, *args, **kwargs)
            if message.startswith(f"cells {pause_after}/"):
                signal.pause()

        B.print = pause_after_checkpoint
    B.main()
