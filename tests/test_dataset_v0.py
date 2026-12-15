"""M2 step 6 tooling (R9): dataset v0 selection rules and the contamination filter's isolation and arithmetic."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_dataset_v0 as B  # noqa: E402
import gen_contamination as C  # noqa: E402
from polyzero.judge.soft import mean_iou  # noqa: E402


def test_split_by_seed_residue():
    got = {s: B.split_of(s) for s in range(80)}
    assert [got[s] for s in (0, 35, 36, 37, 38, 39, 40, 75, 76, 77, 78, 79)] == [
        "train", "train", "val_a", "val_b", "test", "test", "train", "train", "val_a", "val_b", "test", "test"]
    share = {n: sum(B.split_of(s) == n for s in range(4000)) / 4000 for n, _ in B.SPLITS}
    assert share == {"train": 0.9, "val_a": 0.025, "val_b": 0.025, "test": 0.05}


def test_quotas_uniform_and_plain_cap():
    kinds = {"a": ("f", ["tiny", "small"]), "b": ("f", ["small"])}
    q = B.quotas(kinds, 1000, {("a", "tiny"): 7})
    assert q[("a", "tiny", "plain")] == 7  # capped at the distinct hashes
    assert sum(n for (k, _, _), n in q.items() if k == "a") == sum(n for (k, _, _), n in q.items() if k == "b") == 500
    assert q[("b", "small", "plain")] == 100 and q[("b", "small", "hard")] == 150 and q[("b", "small", "varied")] == 250


def _row(k, s, ok=True, h=None, role="train", p="varied", reason=None):
    r = {"kind": k, "budget": "tiny", "preset": p, "seed": s, "ok": ok, "role": role}
    if ok:
        r.update(hash=h or f"{k}{s}", nf_repairs=1)
    else:
        r["reason"] = reason or "gate:float"
    return r


def test_final_applies_drops_canaries_quota_and_cross_cell_duplicates(tmp_path):
    rows = [_row("a", s) for s in range(6)] + [_row("a", 6, ok=False)]
    rows += [_row("b", 0, h="a1"), _row("b", 1), _row("b", 2), _row("h", 0, role="held_out")]
    (tmp_path / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "canaries.jsonl").write_text(json.dumps(dict(_row("a", 2), canary="good")) + "\n")
    meta = {"quota": {"a/tiny/varied": 3, "b/tiny/varied": 2}, "shortfall": {}, "plain_cap": {}}
    (tmp_path / "candidates_meta.json").write_text(json.dumps(meta))
    drop = tmp_path / "drop.jsonl"
    drop.write_text(json.dumps({"kind": "a", "budget": "tiny", "preset": "varied", "seed": 0}) + "\n")

    class A:
        out, drop_ = str(tmp_path), None
    a = A()
    a.drop = [str(drop)]
    B.final(a)
    got = [json.loads(x) for x in (tmp_path / "programs.jsonl").read_text().splitlines()]
    keys = [(r["kind"], r["seed"]) for r in got]
    # a: seed 0 dropped (contamination), 2 is a canary (never trained), quota 3 -> 1, 3, 4
    # b: seed 0 has a's hash "a1" -> duplicate across cells; quota 2 -> 1, 2; held-out kinds have no quota
    assert keys == [("a", 1), ("a", 3), ("a", 4), ("b", 1), ("b", 2), ("h", 0)]
    assert {r["split"] for r in got if r["kind"] == "h"} == {"held_out"}
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert m["excluded_per_kind"]["a"] == {"contamination": 1, "gate:float": 1}
    assert m["excluded_per_kind"]["b"] == {"duplicate_across_cells": 1}
    assert m["shortfall"] == {}
    assert m["programs_sha256"] == B.sha(tmp_path / "programs.jsonl")


def test_popcount_iou_equals_mean_iou():
    rng = np.random.default_rng(0)
    for p in (0.0, 0.05, 0.5):
        a = rng.random((8, 128, 128)) < p
        b = rng.random((8, 128, 128)) < 0.3
        assert C.iou_a(C.pack(a)[None], C.pack(b))[0] == pytest.approx(mean_iou(a, b, 8), abs=1e-12)


@pytest.mark.slow
def test_held_mode_prints_family_counts_only(tmp_path):
    """D45 R7: the held mode never prints a held prop name, a per-kind count or the drop list."""
    folder = tmp_path / "hx"
    folder.mkdir()
    names = ["crate", "barrel"]
    for n in names:
        shutil.copy(ROOT / "examples" / f"{n}.yaml", folder / f"{n}.yaml")
    (folder / "families.yaml").write_text("crate: medieval\nbarrel: medieval\n")
    drop, sealed = tmp_path / "drop.jsonl", tmp_path / "sealed.json"
    env = {"PYTHONHASHSEED": "0", "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": "",
           "OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"}
    out = subprocess.run([sys.executable, str(ROOT / "scripts/gen_contamination.py"), "--refs", "held", "--folders",
                          str(folder), "--gen", "treasure_chest:small:varied:0:6", "--drop", str(drop),
                          "--sealed", str(sealed)], capture_output=True, text=True, env=env, timeout=900, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    for n in names + ["treasure_chest", "seed"]:
        assert n not in out.stdout
    assert "generator family" in out.stdout and "sha256" in out.stdout
    assert json.loads(sealed.read_text())["per_kind"]["treasure_chest"]["checked"] == 6


class _Pool:
    def __init__(self):
        self.jobs = []

    def map(self, f, jobs, chunksize=1):
        self.jobs += jobs
        return [f(j) for j in jobs]


def test_stream_with_the_probe_cache_equals_the_stream_without(monkeypatch):
    def fake(job):
        k, b, p, s = job
        ok = s % 7 != 3
        return {"kind": k, "budget": b, "preset": p, "seed": s, "ok": ok,
                **({"hash": f"h{s % 11}"} if ok else {"reason": "gate:x"})}
    monkeypatch.setattr(B, "evaluate", fake)
    cell = ("a", "tiny", "plain")
    plain, cached = _Pool(), _Pool()
    want = B.stream(plain, cell, 0, 9, 200, print)
    probe = {s: fake(cell + (s,)) for s in range(20)}
    got = B.stream(cached, cell, 0, 9, 200, print, cache=probe)
    assert got == want
    assert not {j[3] for j in cached.jobs} & set(probe)  # probe seeds were not evaluated again
    assert all("reason" not in probe[s] or probe[s]["reason"] != "duplicate_in_cell" for s in probe)  # cache untouched


def test_final_excludes_a_candidate_with_a_canary_nf_hash(tmp_path):
    rows = [_row("a", 0), _row("a", 1, h="same"), _row("a", 2), _row("h", 0, h="same", role="held_out")]
    (tmp_path / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    good = dict(_row("a", B.CANARY_OFFSET + 5, h="same"), canary="good")
    bad = dict(_row("a", 7, ok=False), canary="bad")
    (tmp_path / "canaries.jsonl").write_text(json.dumps(good) + "\n" + json.dumps(bad) + "\n")
    meta = {"quota": {"a/tiny/varied": 5}, "shortfall": {}, "plain_cap": {}}
    (tmp_path / "candidates_meta.json").write_text(json.dumps(meta))

    class A:
        out, drop = str(tmp_path), None
    B.final(A())
    got = [json.loads(x) for x in (tmp_path / "programs.jsonl").read_text().splitlines()]
    assert [(r["kind"], r["seed"]) for r in got] == [("a", 0), ("a", 2)]
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["excluded_per_kind"]["a"]["canary_hash"] == 1 and man["excluded_per_kind"]["h"]["canary_hash"] == 1


@pytest.mark.parametrize("want", [1, 9, 40])
def test_stream_rows_do_not_depend_on_the_chunk_rule(monkeypatch, want):
    def fake(job):
        k, b, p, s = job
        ok = s % 5 != 2
        return {"kind": k, "budget": b, "preset": p, "seed": s, "ok": ok,
                **({"hash": f"h{s % 37}"} if ok else {"reason": "gate:x"})}
    monkeypatch.setattr(B, "evaluate", fake)
    cell = ("a", "tiny", "varied")
    old = B.stream(_Pool(), cell, 0, want, 300, print, chunk=lambda d, ok, n, w: max(64, d * 2))
    new_pool = _Pool()
    new = B.stream(new_pool, cell, 0, want, 300, print)
    one = B.stream(_Pool(), cell, 0, want, 300, print, chunk=lambda d, ok, n, w: 1)
    assert json.dumps(old, sort_keys=True) == json.dumps(new, sort_keys=True) == json.dumps(one, sort_keys=True)
    assert len(new_pool.jobs) <= max(32, 1.5 * len(new[0]))  # no 2x over-evaluation


@pytest.mark.slow
def test_rows_do_not_depend_on_the_worker_count():
    import multiprocessing as mp
    jobs = [("rocket", "tiny", "plain", 0), ("pine_tree", "tiny", "hard", 1), ("fence_section", "small", "varied", 2),
            ("treasure_chest", "tiny", "hard", 3)]
    got = []
    for w in (1, 2):
        with mp.get_context("spawn").Pool(w, initializer=B._init) as pool:
            got.append(pool.map(B.evaluate, jobs, chunksize=1))
    assert json.dumps(got[0], sort_keys=True) == json.dumps(got[1], sort_keys=True)


def test_canaries_spread_and_distinct():
    train = {"a": ("f", ["tiny", "small"]), "b": ("f", ["small"])}
    jobs = B.good_canary_jobs(["a", "b"], train)
    assert len(jobs) == 32 and {j[:3] for j in jobs} == {(k, bb, p) for k in train for bb in train[k][1]
                                                          for p in B.PRESET_SHARE}
    assert [j[3] for j in jobs] == [B.CANARY_OFFSET + j for j in range(32)]
    good_rows = [{"ok": True, "hash": f"g{i % 5}"} for i in range(20)] + [{"ok": False, "reason": "gate:x"}]
    bad_rows = [{"ok": False, "reason": f"gate:{c}", "raw_hash": f"{c}{i % 3}"} for c in "xyz" for i in range(9)]
    g, b = B.pick_canaries(good_rows, bad_rows, per_family=6)
    assert [r["hash"] for r in g] == ["g0", "g1", "g2", "g3", "g4"]
    assert [r["raw_hash"] for r in b] == ["x0", "y0", "z0", "x1", "y1", "z1"]


def test_final_excludes_a_candidate_with_a_bad_canary_raw_hash(tmp_path):
    rows = [_row("a", 0), _row("a", 1, h="rawbad")]
    (tmp_path / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    bad = dict(_row("a", 7, ok=False), canary="bad", raw_hash="rawbad")
    (tmp_path / "canaries.jsonl").write_text(json.dumps(bad) + "\n")
    (tmp_path / "candidates_meta.json").write_text(json.dumps({"quota": {"a/tiny/varied": 5}, "shortfall": {},
                                                               "plain_cap": {}}))

    class A:
        out, drop = str(tmp_path), None
    B.final(A())
    got = [json.loads(x) for x in (tmp_path / "programs.jsonl").read_text().splitlines()]
    assert [r["seed"] for r in got] == [0]


def test_select_excludes_a_synthetic_canary_by_raw_hash_across_seed_streams():
    train = {"a": ("f", ["tiny"])}
    k, b, p, s = B.good_canary_jobs(["a"], train)[0]
    bad = dict(_row(k, s, ok=False, p=p), canary="bad", corrupt="float_part", raw_hash="rawbad")
    rows = [_row(k, 0, p=p), _row(k, 1, h=bad["raw_hash"], p=p)]
    assert s == B.CANARY_OFFSET
    assert {(r["kind"], r["budget"], r["preset"], r["seed"]) for r in rows}.isdisjoint({(k, b, p, s)})
    got, _, excluded = B.select(rows, {(k, b, p): 2}, set(), [bad])
    assert [r["seed"] for r in got] == [0]
    assert excluded[k] == {"canary_hash": 1}


def test_uncorrupted_evaluation_matches_frozen_rows():
    B._init("torch")
    path = ROOT / "tests/fixtures/canary_evaluate_before.jsonl"
    frozen = path.read_bytes()
    jobs = [B.canary_job(row) for row in map(json.loads, frozen.splitlines())]
    actual = "".join(json.dumps(B._evaluate(job), sort_keys=True) + "\n" for job in jobs)
    assert actual.encode() == frozen
    assert B.evaluate(jobs[0] + (True,)) == json.loads(frozen.splitlines()[0])


def test_xcheck_selection_is_by_job_and_near_limit_uses_the_hidden_limits():
    jobs = [("a", "tiny", "varied", s) for s in range(4000)]
    picked = [j for j in jobs if B.xcheck_by_job(j)]
    assert 80 <= len(picked) <= 170 and picked == [j for j in jobs if B.xcheck_by_job(j)]  # ~1/32, deterministic
    assert B.xcheck_by_job(("a", "tiny", "varied", B.CANARY_OFFSET + 3))
    cfg = {"hidden": {"max_enclosed_area_fraction": .3, "max_shell_fraction": .95, "max_coincident_shell_fraction": .5,
                      "max_same_part_overlap": .1}}
    far = {"enclosed_area": .1, "shell": .5, "coincident_shell": .1, "overlap": 0.0}
    assert not B.near_limit([far], cfg)
    assert B.near_limit([far, dict(far, shell=.9)], cfg) and B.near_limit([dict(far, overlap=.095)], cfg)


@pytest.mark.slow
def test_native_rows_equal_torch_rows(monkeypatch):
    from polyzero import native
    from polyzero.render import raster
    if native.lib() is None:
        pytest.skip(f"native library refused: {native.why_not()}")
    jobs = [("rocket", "medium", "hard", 1), ("pine_tree", "small", "varied", 2), ("treasure_chest", "small", "hard", 3),
            ("fence_section", "tiny", "plain", 4), ("rocket", "tiny", "varied", B.CANARY_OFFSET)]
    jobs.append(jobs[-1] + (True, "duplicate_part"))
    B._init("torch")
    ref = [B.evaluate(j) for j in jobs]
    monkeypatch.setattr(raster, "_caller_ok", lambda: True)
    from polyzero.judge import hidden
    keep = hidden.measure
    try:
        B._init("native")
        got = [B.evaluate(j) for j in jobs]
    finally:
        raster._BACKEND = "torch"
        hidden.measure = keep
    assert [{k: v for k, v in r.items() if k != "xcheck"} for r in got] == ref
    assert got[-1]["xcheck"] == "canary"
    assert got[-1]["reason"].startswith("gate:duplicate_surface")


@pytest.mark.parametrize("over", [1.0, 1.1])
def test_topup_after_drops_gives_the_same_final_set_as_one_long_stream(monkeypatch, over):
    """Ruling Q3: a short candidates run + contamination drops + top-up = one long stream + the same drops."""
    def fake(job):
        k, b, p, s = job
        ok = s % 5 != 2
        h = f"a{s % 13}" if k == "b" and s % 4 == 0 else f"{k}{s % 9}"  # in-cell and cross-cell (b -> a) duplicates
        return {"kind": k, "budget": b, "preset": p, "seed": s, "ok": ok, **({"hash": h} if ok else {"reason": "gate:x"})}
    monkeypatch.setattr(B, "evaluate", fake)
    q = {("a", "tiny", "varied"): 6, ("b", "tiny", "varied"): 5, ("c", "tiny", "varied"): 4}
    drops = {("a", "tiny", "varied", s) for s in (0, 1, 3)} | {("b", "tiny", "varied", 1), ("c", "tiny", "varied", 0)}
    canaries = [dict(fake(("c", "tiny", "varied", 1)), seed=2_000_001)]  # c's seed 1 hash is a canary's

    def run(want_of):
        rows = []
        for cell, n in sorted(q.items()):
            got, _ = B.stream(_Pool(), cell, 0, want_of(n), 5 * n, print)
            rows += [dict(r, role="train") for r in got]
        return rows

    short = run(lambda n: int(n * over + 0.999))
    new = B.topup_rows(_Pool(), short, q, drops, canaries)
    assert new, "the fixture must need a top-up"
    got, taken, _ = B.select(short + new, q, drops, canaries)
    long_rows = run(lambda n: 5 * n)  # the cap: as long as a stream can go
    want, taken_long, _ = B.select(long_rows, q, drops, canaries)
    assert got == want and taken == taken_long
    assert all(taken[c] == n for c, n in q.items())
    # top-up rows continue each cell's stream: no seed evaluated twice, same rows as the long stream
    long_by = {(r["kind"], r["seed"]): r for r in long_rows}
    assert all(long_by[(r["kind"], r["seed"])] == r for r in short + new)
    assert len({(r["kind"], r["seed"]) for r in short + new}) == len(short + new)


def test_every_stage_runs_its_own_function():
    assert B.STAGES == {"candidates": B.candidates, "topup": B.topup, "final": B.final}
