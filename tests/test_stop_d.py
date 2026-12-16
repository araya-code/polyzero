"""Tests for scripts/stop_d.py registration, reservation, regeneration, precision, and void verdict (items 1, 2, 7)."""
import fcntl
import json
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import canary_check  # noqa: E402
import eval_step7  # noqa: E402
import stop_d as SD  # noqa: E402
from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.gen import generate  # noqa: E402
from polyzero.kernel import width_nf  # noqa: E402
from polyzero.model import fields as F  # noqa: E402
from polyzero.model import inputs  # noqa: E402

CFG = load_config()


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)


def _setup_stop_d_env(tmp_path, monkeypatch, test_ious=(0.9, 0.9)):
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "README.md").write_text("init\n")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "init")

    data = tmp_path / "data"
    data.mkdir()

    # Build 2 real test programs and 1 real held_out program (or use registered pilot kinds).
    prog_specs = [
        ("rocket", "tiny", "plain", 38, "test"),
        ("pine_tree", "tiny", "plain", 39, "test"),
        ("fence_section", "tiny", "plain", 0, "held_out"),
    ]
    prog_rows = []
    per_kind = {}
    for k, b, p, s, sp in prog_specs:
        nf, _, _ = width_nf.normalise(generate(k, b, p, s, CFG), CFG, check=False)
        prog_rows.append({"kind": k, "budget": b, "preset": p, "seed": s, "split": sp,
                          "hash": ir.canonical_hash(nf, CFG), "nf_repairs": 0})
        per_kind.setdefault(k, {})[sp] = per_kind.get(k, {}).get(sp, 0) + 1

    prog_path = data / "programs.jsonl"
    prog_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in prog_rows))
    can_path = data / "canaries.jsonl"
    can_path.write_text(json.dumps({"kind": "rocket", "canary": "good"}) + "\n"
                        + json.dumps({"kind": "rocket", "canary": "bad"}) + "\n")
    can_sha = inputs.sha256(can_path)
    man_path = data / "manifest.json"
    man_path.write_text(json.dumps({
        "programs": len(prog_rows),
        "programs_sha256": inputs.sha256(prog_path),
        "canaries_sha256": can_sha,
        "per_kind": per_kind,
    }))
    ckpt_path = data / "best.pt"
    torch.save({"model": {}, "preset": "nano15", "step": 100, "stage": "policy", "usable": True}, ckpt_path)

    reg = {
        "look_id": "look_001",
        "ckpt_sha256": inputs.sha256(ckpt_path),
        "programs_sha256": inputs.sha256(prog_path),
        "manifest_sha256": inputs.sha256(man_path),
        "canaries_sha256": can_sha,
        "fields_sha256": inputs.sha256(F.TABLE),
        "preset": "nano15",
        "threads": 4,
        "test_count": 2,
        "held_out_count": 1,
    }
    reg_path = repo / "reg.json"
    reg_path.write_text(json.dumps(reg, indent=1))
    _git(repo, "add", "reg.json")
    _git(repo, "commit", "-m", "add registration")

    monkeypatch.setattr(SD, "ROOT", repo)
    monkeypatch.setattr(SD, "LOOKS", tmp_path / "LOOKS.jsonl")
    monkeypatch.setattr(SD, "require_clean", lambda: None)
    monkeypatch.setattr(SD, "provenance", lambda **kw: {
        "git": _git(repo, "rev-parse", "HEAD").stdout.strip(),
        "clean": True,
        **{f"{k}_sha256": inputs.sha256(v) for k, v in kw.items() if v},
    })
    dummy_prog = ir.load(ROOT / "examples" / "crate.yaml")
    monkeypatch.setattr(SD, "files", lambda folder, pattern: [
        (f"{folder}/{i}", dummy_prog, None) for i in range(7 if folder == "examples" else 45)
    ])
    monkeypatch.setattr(SD, "make", lambda preset, cfg: SimpleNamespace(eval=lambda: None))
    monkeypatch.setattr(SD, "load_weights", lambda m, sd: [])
    monkeypatch.setattr(canary_check, "check", lambda *a, **kw: {"ok": True, "n": 2, "misses": [], "seconds": 0.0})

    test_iter = iter(test_ious)

    def fake_decode(model, name, prog, cfg):
        iou = next(test_iter) if name.startswith(("rocket/", "pine_tree/")) else 0.5
        return {"name": name, "iou": iou, "raw_iou": iou, "gate": [], "error": None,
                "tokens": 10, "parts": 2, "seconds": 0.01}

    monkeypatch.setattr(eval_step7, "decode_score", fake_decode)

    return SimpleNamespace(
        repo=repo, data=data, ckpt=ckpt_path, programs=prog_path, manifest=man_path,
        canaries=can_path, canaries_sha=can_sha, reg_path=reg_path, reg=reg,
    )


def _run_stop_d(monkeypatch, env, out_dir, extra=()):
    argv = [
        "stop_d.py", "--ckpt", str(env.ckpt), "--programs", str(env.programs),
        "--manifest", str(env.manifest), "--canaries", str(env.canaries),
        "--canaries-sha", env.canaries_sha, "--registration", str(env.reg_path),
        "--out", str(out_dir), *extra,
    ]
    monkeypatch.setattr("sys.argv", argv)
    SD.main()


def test_stop_d_requires_committed_registration_and_checks_all_fields(tmp_path, monkeypatch):
    env = _setup_stop_d_env(tmp_path, monkeypatch)

    # 1. Missing --registration on real run
    monkeypatch.setattr("sys.argv", [
        "stop_d.py", "--ckpt", str(env.ckpt), "--programs", str(env.programs),
        "--manifest", str(env.manifest), "--canaries", str(env.canaries),
        "--canaries-sha", env.canaries_sha, "--out", str(tmp_path / "no_reg"),
    ])
    with pytest.raises(SystemExit, match="registration"):
        SD.main()

    # 2. Dirty registration file refused before reserving a look
    env.reg_path.write_text(json.dumps({**env.reg, "look_id": "dirty"}))
    with pytest.raises(SystemExit, match="uncommitted"):
        _run_stop_d(monkeypatch, env, tmp_path / "dirty_reg")
    assert not SD._looks_dir().exists()
    _git(env.repo, "checkout", "--", "reg.json")

    # 3. Mismatched values refused before reserving a look (e.g. wrong preset or test_count)
    for patch_reg in ({"preset": "nano5"}, {"threads": 2}, {"test_count": 99}, {"ckpt_sha256": "0" * 64}):
        bad = env.repo / "bad_reg.json"
        bad.write_text(json.dumps({**env.reg, **patch_reg}))
        _git(env.repo, "add", "bad_reg.json")
        _git(env.repo, "commit", "-m", "bad reg")
        monkeypatch.setattr("sys.argv", [
            "stop_d.py", "--ckpt", str(env.ckpt), "--programs", str(env.programs),
            "--manifest", str(env.manifest), "--canaries", str(env.canaries),
            "--canaries-sha", env.canaries_sha, "--registration", str(bad),
            "--out", str(tmp_path / "bad_out"),
        ])
        with pytest.raises(SystemExit, match="refusing"):
            SD.main()
        assert not SD._looks_dir().exists()


def test_stop_d_look_reservation_blocks_reuse_across_worktrees_and_same_ckpt(tmp_path, monkeypatch):
    env = _setup_stop_d_env(tmp_path, monkeypatch, test_ious=(0.90, 0.90))
    out1 = tmp_path / "out1"
    _run_stop_d(monkeypatch, env, out1)

    look_file = SD._looks_dir() / "look_001.json"
    assert look_file.is_file()
    look_doc = json.loads(look_file.read_text())
    assert look_doc["status"] == "passed"
    assert look_doc["bar_met"] is True

    # Reusing the same look_id is refused (even from another worktree!).
    wt2 = tmp_path / "wt2"
    _git(env.repo, "worktree", "add", str(wt2), "-b", "wt2")
    monkeypatch.setattr(SD, "ROOT", wt2)
    with pytest.raises(SystemExit, match="already used"):
        monkeypatch.setattr("sys.argv", [
            "stop_d.py", "--ckpt", str(env.ckpt), "--programs", str(env.programs),
            "--manifest", str(env.manifest), "--canaries", str(env.canaries),
            "--canaries-sha", env.canaries_sha, "--registration", str(wt2 / "reg.json"),
            "--out", str(tmp_path / "out_wt2"),
        ])
        SD.main()

    # Using another look_id with the SAME checkpoint sha is also refused.
    reg2 = wt2 / "reg2.json"
    reg2.write_text(json.dumps({**env.reg, "look_id": "look_002"}))
    _git(wt2, "add", "reg2.json")
    _git(wt2, "commit", "-m", "reg2")
    with pytest.raises(SystemExit, match="already used"):
        monkeypatch.setattr("sys.argv", [
            "stop_d.py", "--ckpt", str(env.ckpt), "--programs", str(env.programs),
            "--manifest", str(env.manifest), "--canaries", str(env.canaries),
            "--canaries-sha", env.canaries_sha, "--registration", str(reg2),
            "--out", str(tmp_path / "out_dup_ckpt"),
        ])
        SD.main()


def _reserve(root, look_id):
    actual = {key: key for key in SD.REQUIRED_REG_KEYS if key.endswith("_sha256")}
    return SD._reserve_look(
        {"look_id": look_id, "preset": "nano15", "test_count": 1, "held_out_count": 0},
        root / "reg.json", actual, SimpleNamespace(threads=4, out=root / "out", ckpt=root / "best.pt"),
        {"git": "test"}, root=root,
    )


def _reservation_worker(root, look_id, ready, scanned, release, result):
    glob = Path.glob

    def gated_glob(path, pattern):
        rows = list(glob(path, pattern))
        if path.name == "polyzero_looks":
            scanned.set()
            if not release.wait(10):
                raise RuntimeError("test timed out waiting for the scan gate")
        return rows

    Path.glob = gated_glob
    ready.set()
    try:
        result.put(("ok", _reserve(root, look_id).stem))
    except SystemExit as e:
        result.put(("refused", str(e)))
    finally:
        Path.glob = glob


def test_stop_d_shared_lock_blocks_the_scan(tmp_path):
    _git(tmp_path, "init")
    ctx = mp.get_context("spawn")
    ready, scanned, release = [ctx.Event() for _ in range(3)]
    release.set()
    result = ctx.Queue()
    child = ctx.Process(target=_reservation_worker, args=(tmp_path, "look", ready, scanned, release, result))
    try:
        with (tmp_path / ".git/polyzero_looks.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            child.start()
            assert ready.wait(15)
            assert not scanned.wait(0.5), "reservation scanned while the other process held the lock"
        assert result.get(timeout=10) == ("ok", "look")
    finally:
        child.join(10)
        if child.is_alive():
            child.terminate()
            child.join()


def test_stop_d_two_processes_reserve_one_checkpoint_once(tmp_path):
    repo, worktree = tmp_path / "repo", tmp_path / "other"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "--allow-empty", "-m", "init")
    _git(repo, "worktree", "add", "--detach", str(worktree))
    ctx = mp.get_context("spawn")
    release, result = ctx.Event(), ctx.Queue()
    states = []
    try:
        for root, look_id in [(repo, "first"), (worktree, "second")]:
            ready, scanned = ctx.Event(), ctx.Event()
            child = ctx.Process(target=_reservation_worker, args=(root, look_id, ready, scanned, release, result))
            child.start()
            states.append((child, scanned))
            assert ready.wait(15)
            if look_id == "first":
                assert scanned.wait(10)
        states[1][1].wait(0.5)  # Let a contender without the lock finish its scan before either writes.
        release.set()
        outcomes = sorted(result.get(timeout=10) for _ in states)
        assert outcomes[0] == ("ok", "first")
        assert outcomes[1][0] == "refused" and "already used" in outcomes[1][1]
        assert [p.stem for p in SD._looks_dir(repo).glob("*.json")] == ["first"]
    finally:
        release.set()
        for child, _ in states:
            child.join(10)
            if child.is_alive():
                child.terminate()
                child.join()


def test_stop_d_exclusive_open_refuses_file_created_after_scan(tmp_path, monkeypatch):
    _git(tmp_path, "init")
    path = SD._looks_dir(tmp_path) / "look.json"
    real_open = SD.os.open

    def plant_before_open(file, flags, mode=0o777, **kwargs):
        if file == path:
            path.write_text("planted")
        return real_open(file, flags, mode, **kwargs)

    monkeypatch.setattr(SD.os, "open", plant_before_open)
    with pytest.raises(SystemExit, match="already exists"):
        _reserve(tmp_path, "look")
    assert path.read_text() == "planted"


def test_stop_d_smoke_uses_train_kind_and_seed_even_when_labels_lie(tmp_path, monkeypatch):
    import build_dataset_v0
    import polyzero.gen

    env = _setup_stop_d_env(tmp_path, monkeypatch, test_ious=(0.9,) * 4)
    monkeypatch.setattr(build_dataset_v0, "kinds_v1", lambda: (
        {"rocket": ("f", ["tiny"])}, {"pine_tree": ("f", ["tiny"])}
    ))
    specs = [("rocket", 38, "train"), ("pine_tree", 0, "train"),
             ("pine_tree", 1, "held_out"), ("rocket", 0, "test")]
    rows = []
    for kind, seed, split in specs:
        nf, _, _ = width_nf.normalise(generate(kind, "tiny", "plain", seed, CFG), CFG, check=False)
        rows.append({"kind": kind, "budget": "tiny", "preset": "plain", "seed": seed, "split": split,
                     "hash": ir.canonical_hash(nf, CFG)})
    env.programs.write_text("".join(json.dumps(row) + "\n" for row in rows))

    generated = []

    def record_generate(kind, budget, preset, seed, cfg):
        generated.append((kind, seed))
        return generate(kind, budget, preset, seed, cfg)

    monkeypatch.setattr(polyzero.gen, "generate", record_generate)
    out = tmp_path / "smoke"
    _run_stop_d(monkeypatch, env, out, ("--smoke",))
    assert generated == [("rocket", 0)]
    scored = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    assert [row["name"] for row in scored if row["set"] in ("test", "held_out")] == ["rocket/tiny/plain/0"]


def test_stop_d_registration_detects_assume_unchanged(tmp_path, monkeypatch):
    env = _setup_stop_d_env(tmp_path, monkeypatch)
    _git(env.repo, "update-index", "--assume-unchanged", "reg.json")
    env.reg_path.write_text(json.dumps({**env.reg, "look_id": "hidden_edit"}))
    assert not _git(env.repo, "status", "--porcelain").stdout
    with pytest.raises(SystemExit, match="uncommitted"):
        _run_stop_d(monkeypatch, env, tmp_path / "out")
    assert not SD._looks_dir().exists()


@pytest.mark.parametrize("fault, status", [
    ("output", "void_before_decode"),
    ("weights", "void_before_decode"),
    ("decode", "void_error"),
])
def test_stop_d_records_failures_around_first_decode(tmp_path, monkeypatch, fault, status):
    env = _setup_stop_d_env(tmp_path, monkeypatch)
    out = tmp_path / "out"

    def fail(*args, **kwargs):
        raise RuntimeError(f"{fault} failure")

    if fault == "output":
        mkdir = Path.mkdir

        def fail_output(path, *args, **kwargs):
            if path == out:
                fail()
            return mkdir(path, *args, **kwargs)

        monkeypatch.setattr(Path, "mkdir", fail_output)
    elif fault == "weights":
        monkeypatch.setattr(SD, "load_weights", fail)
    else:
        monkeypatch.setattr(eval_step7, "decode_score", fail)

    with pytest.raises(RuntimeError if fault == "decode" else SystemExit, match=f"{fault} failure"):
        _run_stop_d(monkeypatch, env, out)
    look = json.loads((SD._looks_dir() / "look_001.json").read_text())
    assert look["status"] == status
    assert look["bar_met"] is None


@pytest.mark.parametrize("split", ["test", "train", "val_a", "val_b"])
def test_stop_d_void_before_decode_on_corrupt_programs(tmp_path, monkeypatch, split):
    env = _setup_stop_d_env(tmp_path, monkeypatch)
    # Keep the manifest and registration consistent with the file so only regeneration can catch the bad hash.
    rows = [json.loads(x) for x in env.programs.read_text().splitlines()]
    if split == "test":
        rows[0]["hash"] = "deadbeef" * 8
    else:
        rows.append(dict(rows[0], split=split, seed={"train": 0, "val_a": 36, "val_b": 37}[split],
                         hash="deadbeef" * 8))
    env.programs.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    man = json.loads(env.manifest.read_text())
    man["programs_sha256"] = inputs.sha256(env.programs)
    man["programs"] = len(rows)
    if split != "test":
        man["per_kind"][rows[0]["kind"]][split] = 1
    env.manifest.write_text(json.dumps(man))
    reg = {**env.reg, "programs_sha256": man["programs_sha256"], "manifest_sha256": inputs.sha256(env.manifest)}
    env.reg_path.write_text(json.dumps(reg))
    _git(env.repo, "add", "reg.json")
    _git(env.repo, "commit", "-m", "update reg")

    decoded = []
    decode_score = eval_step7.decode_score

    def record_decode(*args):
        decoded.append(args[1])
        return decode_score(*args)

    monkeypatch.setattr(eval_step7, "decode_score", record_decode)

    out = tmp_path / "void_out"
    with pytest.raises(SystemExit, match="void_before_decode"):
        _run_stop_d(monkeypatch, env, out)
    assert decoded == []
    look_doc = json.loads((SD._looks_dir() / "look_001.json").read_text())
    assert look_doc["status"] == "void_before_decode"
    assert look_doc["bar_met"] is None
    assert json.loads((out / "summary.json").read_text())["bar_met"] is None

    # A voided look_id cannot be reused either.
    with pytest.raises(SystemExit, match="already used"):
        _run_stop_d(monkeypatch, env, tmp_path / "void_retry")


def test_stop_d_full_precision_bar_and_null_bar_met_for_smoke_and_canary_miss(tmp_path, monkeypatch):
    # 0.849996 rounds to 0.85000 at 5 decimals, but must NOT meet the 0.85 bar!
    env = _setup_stop_d_env(tmp_path, monkeypatch, test_ious=(0.849996, 0.849996))
    out = tmp_path / "precision_out"
    _run_stop_d(monkeypatch, env, out)
    res = json.loads((out / "summary.json").read_text())
    assert res["test_mean_iou"] == pytest.approx(0.849996, abs=1e-12)
    assert res["bar_met"] is False
    look_doc = json.loads((SD._looks_dir() / "look_001.json").read_text())
    assert look_doc["status"] == "failed"
    assert look_doc["bar_met"] is False

    # Smoke mode: bar_met is null even when mean >= 0.85
    env2 = _setup_stop_d_env(tmp_path / "s2", monkeypatch, test_ious=(0.95, 0.95))
    out_smoke = tmp_path / "smoke_out"
    monkeypatch.setattr("sys.argv", [
        "stop_d.py", "--ckpt", str(env2.ckpt), "--programs", str(env2.programs),
        "--manifest", str(env2.manifest), "--canaries", str(env2.canaries),
        "--canaries-sha", env2.canaries_sha, "--out", str(out_smoke), "--smoke",
    ])
    SD.main()
    smoke_res = json.loads((out_smoke / "summary.json").read_text())
    assert smoke_res["bar_met"] is None
    assert smoke_res["status"] == "smoke"

    # Canary miss after decode: bar_met is null and look status is void_canary_after
    env3 = _setup_stop_d_env(tmp_path / "s3", monkeypatch, test_ious=(0.95, 0.95))
    calls = iter([{"ok": True, "n": 2, "misses": [], "seconds": 0.0},
                  {"ok": False, "n": 2, "misses": ["bad"], "seconds": 0.0}])
    monkeypatch.setattr(canary_check, "check", lambda *a, **kw: next(calls))
    out_cm = tmp_path / "canary_miss_out"
    with pytest.raises(SystemExit, match="void"):
        _run_stop_d(monkeypatch, env3, out_cm)
    cm_res = json.loads((out_cm / "summary.json").read_text())
    assert cm_res["bar_met"] is None
    assert cm_res["status"] == "void_canary_after"
    cm_look = json.loads((SD._looks_dir() / "look_001.json").read_text())
    assert cm_look["status"] == "void_canary_after"
    assert cm_look["bar_met"] is None


def test_stop_d_refuses_held_out_symlink(tmp_path, monkeypatch):
    link = tmp_path / "h2_link"
    link.symlink_to(ROOT / "targets" / "h2")
    monkeypatch.setattr("sys.argv", [
        "stop_d.py", "--ckpt", str(link / "best.pt"), "--programs", str(tmp_path / "p"),
        "--manifest", str(tmp_path / "m"), "--canaries", str(tmp_path / "c"),
        "--canaries-sha", "0" * 64, "--out", str(tmp_path / "out"),
    ])
    with pytest.raises(SystemExit, match="held-out"):
        SD.main()


def test_parallel_regeneration_equals_serial_and_catches_a_bad_hash():
    items = []
    for seed in range(3):
        for kind in ("pine_tree", "fence_section"):
            prog = generate(kind, "small", "varied", seed, CFG)
            nf, _, _ = width_nf.normalise(prog, CFG, check=False)
            row = {"kind": kind, "budget": "small", "preset": "varied", "seed": seed, "split": "test",
                   "hash": ir.canonical_hash(nf, CFG)}
            items.append((f"{kind}/small/varied/{seed}", row))
    serial = list(SD._regenerate_all(items, CFG))
    pooled = list(SD._regenerate_all(items, CFG, workers=2, pool_from=1))
    assert [r[0] for r in pooled] == [rid for rid, _ in items]
    assert [(r[0], ir.canonical_hash(r[1], CFG), r[2]) for r in pooled] == \
        [(r[0], ir.canonical_hash(r[1], CFG), r[2]) for r in serial]
    items[-1] = (items[-1][0], dict(items[-1][1], hash="deadbeef" * 8))
    with pytest.raises(SD._HashMismatch, match="hash mismatch in test"):
        list(SD._regenerate_all(items, CFG, workers=2, pool_from=1))


def test_stop_d_refuses_a_checkpoint_without_a_passed_end_check(tmp_path, monkeypatch):
    env = _setup_stop_d_env(tmp_path, monkeypatch)
    for usable in (None, False):
        z = torch.load(env.ckpt, map_location="cpu", weights_only=False)
        z.pop("usable", None)
        if usable is not None:
            z["usable"] = usable
        torch.save(z, env.ckpt)
        env.reg_path.write_text(json.dumps({**env.reg, "ckpt_sha256": inputs.sha256(env.ckpt)}))
        _git(env.repo, "add", "reg.json")
        _git(env.repo, "commit", "-m", f"usable {usable}")
        with pytest.raises(SystemExit, match="not marked usable"):
            _run_stop_d(monkeypatch, env, tmp_path / f"out_{usable}")
        assert not list(SD._looks_dir().glob("*.json"))  # refused before the look is reserved
