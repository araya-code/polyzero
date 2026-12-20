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


def _meta(out, quota, shortfall=None, plain_cap=None):
    return {
        "quota": quota,
        "candidates_sha256": B.sha(out / "candidates.jsonl"),
        "canaries_sha256": B.sha(out / "canaries.jsonl"),
        "shortfall": {} if shortfall is None else shortfall,
        "plain_cap": {} if plain_cap is None else plain_cap,
        "fields_sha256": B.sha(ROOT / "docs/m2/actions_v1_fields.yaml"),
        "code_sha256": B._code_shas(),
    }


def test_final_applies_drops_canaries_quota_and_cross_cell_duplicates(tmp_path):
    rows = [_row("a", s) for s in range(6)] + [_row("a", 6, ok=False)]
    rows += [_row("b", 0, h="a1"), _row("b", 1), _row("b", 2), _row("h", 0, role="held_out")]
    (tmp_path / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "canaries.jsonl").write_text(json.dumps(dict(_row("a", 2), canary="good")) + "\n")
    (tmp_path / "candidates_meta.json").write_text(json.dumps(_meta(tmp_path, {"a/tiny/varied": 3, "b/tiny/varied": 2})))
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

    def imap_unordered(self, f, jobs):
        indexed = list(jobs)
        self.jobs.extend(job for _, job in indexed)
        return map(f, reversed(indexed))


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


def test_stream_with_a_zero_quota_gives_no_rows_and_is_not_short():
    pool = _Pool()
    assert B.stream(pool, ("a", "tiny", "plain"), 0, 0, 5, print) == ([], False)
    assert pool.jobs == []


def test_final_excludes_a_candidate_with_a_canary_nf_hash(tmp_path):
    rows = [_row("a", 0), _row("a", 1, h="same"), _row("a", 2), _row("h", 0, h="same", role="held_out")]
    (tmp_path / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    good = dict(_row("a", B.CANARY_OFFSET + 5, h="same"), canary="good")
    bad = dict(_row("a", 7, ok=False), canary="bad")
    (tmp_path / "canaries.jsonl").write_text(json.dumps(good) + "\n" + json.dumps(bad) + "\n")
    (tmp_path / "candidates_meta.json").write_text(json.dumps(_meta(tmp_path, {"a/tiny/varied": 5})))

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
    for workers in (1, 3):
        with mp.get_context("spawn").Pool(workers, initializer=B._init) as pool:
            rows = B.evaluate_batch(pool, jobs)
        assert [row["seed"] for row in rows] == [job[3] for job in jobs]
        got.append("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode())
    assert got[0] == got[1]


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
    (tmp_path / "candidates_meta.json").write_text(json.dumps(_meta(tmp_path, {"a/tiny/varied": 5})))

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


@pytest.mark.slow
def test_native_hidden_candidate_rows_equal_numpy(monkeypatch):
    from time import process_time

    from polyzero import native
    if native.lib() is None:
        pytest.skip(f"native library refused: {native.why_not()}")
    monkeypatch.setattr(sys.modules["__main__"], "__file__", B.__file__, raising=False)
    cells = [("rocket", "tiny"), ("pine_tree", "tiny"), ("treasure_chest", "tiny"), ("fence_section", "tiny")]
    cpu = {"numpy": 0., "native": 0.}
    try:
        for kind, budget in cells:
            for preset in B.PRESET_SHARE:
                for seed in range(4):
                    job = (kind, budget, preset, seed)
                    rows = {}
                    for backend in (("native", "numpy") if seed % 2 else ("numpy", "native")):
                        B._init("native", backend)
                        start = process_time()
                        rows[backend] = B.evaluate(job)
                        cpu[backend] += process_time() - start
                    assert json.dumps(rows["native"], sort_keys=True) == json.dumps(rows["numpy"], sort_keys=True), job
    finally:
        B._init()
    print("CPU-s/candidate", {backend: seconds / 48 for backend, seconds in cpu.items()})


@pytest.mark.parametrize("args, message", [
    (["candidates"], "requires --judge-raster native"),
    (["topup", "--judge-raster", "native"], "only allowed for candidates"),
    (["final", "--judge-raster", "native"], "only allowed for candidates"),
])
def test_dataset_rejects_unsupported_native_hidden(args, message, capsys):
    with pytest.raises(SystemExit) as error:
        B.main([*args, "--judge-hidden", "native"])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_other_main_cannot_start_native_hidden_candidates(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules["__main__"], "__file__", "scripts/value_labels.py", raising=False)
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    out = tmp_path / "candidates"
    with pytest.raises(SystemExit, match="requires scripts/build_dataset_v0.py as the main script"):
        B.main(["candidates", "--out", str(out), "--judge-raster", "native", "--judge-hidden", "native"])
    assert not out.exists()


@pytest.mark.parametrize("mode", ["near_limit", "offset_canary", "forced_canary"])
def test_hidden_measure_mismatch_voids_candidates(tmp_path, monkeypatch, mode):
    from types import SimpleNamespace
    from polyzero import gen, native
    from polyzero.gen import judge_fast
    from polyzero.render import raster

    monkeypatch.setattr(sys.modules["__main__"], "__file__", B.__file__, raising=False)
    monkeypatch.setattr(gen, "registry", lambda: {"rocket": object()})
    monkeypatch.setattr(B, "kinds_v1", lambda: ({"rocket": ("scifi", ["tiny"])}, {}))
    monkeypatch.setattr(native, "lib", lambda: object())
    monkeypatch.setattr(native, "provenance", lambda: {})
    monkeypatch.setattr(judge_fast, "XCHECK_MOD", 2**256)
    terminated = []

    class Pool(_Pool):
        def __init__(self, workers, initializer, initargs):
            super().__init__()
            initializer(*initargs)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            B._init()

        def terminate(self):
            terminated.append(True)

    monkeypatch.setattr(B.mp, "get_context", lambda _: SimpleNamespace(Pool=Pool))
    real_batch = B.evaluate_batch

    def batch(pool, jobs):
        if mode == "offset_canary":
            jobs = [(k, b, p, s + B.CANARY_OFFSET) for k, b, p, s in jobs]
        if mode == "forced_canary":
            jobs = [(*job, True) for job in jobs]
        real_batch(pool, jobs)
        pytest.fail("the mismatched batch returned rows")

    def evaluate(job, measures):
        shell = B._CFG["hidden"]["max_shell_fraction"] * .95 if mode == "near_limit" else 0.
        measures.append({"enclosed_area": 0., "shell": shell, "coincident_shell": 0., "overlap": 0.,
                         "changed": judge_fast.backend() == "native"})
        return _row(job[0], job[3], p=job[2], ok=mode == "near_limit")

    monkeypatch.setattr(B, "evaluate_batch", batch)
    monkeypatch.setattr(B, "_evaluate", evaluate)
    (tmp_path / "candidates_meta.json").write_text("{}")
    opts = SimpleNamespace(out=tmp_path, train=12, held=0, over=1., allow_missing=False, kinds=None,
                           plain_probe=1, workers=1, judge_raster="native", judge_hidden="native")
    with pytest.raises(raster.RasterMismatch, match="hidden measures differ"):
        B.candidates(opts)
    assert terminated == [True]
    assert not (tmp_path / "candidates_meta.json").exists()
    assert not (tmp_path / "canaries.jsonl").exists()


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


def test_frozen_codec_uses_table_checks_masks_and_separates_reasons(monkeypatch, tmp_path):
    from polyzero import ir
    from polyzero.model import actions as A
    from polyzero.model import fields as F
    from polyzero.model import legality as L
    from polyzero.model import width_mask as W

    B._init("torch")
    prog = ir.load(ROOT / "examples" / "crate.yaml")
    monkeypatch.setattr("polyzero.gen.generate", lambda *a: prog)
    monkeypatch.setattr("polyzero.judge.checks.check", lambda *a, **kw: [])
    monkeypatch.setattr("polyzero.judge.hidden.measure", lambda *a, **kw: {"shell": 0.1})

    seen_c = []
    real_encode = A.encode

    def spy_encode(p, cfg, c=None, **kw):
        seen_c.append(c)
        return real_encode(p, cfg, c=c, **kw)

    monkeypatch.setattr(A, "encode", spy_encode)
    ok_row = B._evaluate(("crate", "tiny", "plain", 0))
    assert ok_row["ok"]
    assert seen_c and seen_c[0] == F.codec_options(F.table())

    # Legality failure is rejected with codec:legality.
    monkeypatch.setattr(L, "check_tokens", lambda *a, **kw: [(1, "token", 0)])
    leg_row = B._evaluate(("crate", "tiny", "plain", 0))
    assert not leg_row["ok"] and leg_row["reason"] == "codec:legality"
    monkeypatch.undo()

    # Rule-B width mask rejection on an OP width field -> codec:width_mask.
    B._init("torch")
    bevel_prog = ir.Program("bev", 1, ["#FFFFFF"], "tiny", [
        ir.Part("body", [
            ir.Op("prim", {"type": "box", "size": [0.4, 0.4, 0.4]}),
            ir.Op("bevel", {"edges": "all", "segments": 1, "width": 0.02}),
            ir.Op("xform", {"translate": [0.0, 0.0, 0.2], "rotate": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]}),
        ]),
    ])
    monkeypatch.setattr("polyzero.gen.generate", lambda *a: bevel_prog)
    monkeypatch.setattr("polyzero.judge.checks.check", lambda *a, **kw: [])
    monkeypatch.setattr("polyzero.judge.hidden.measure", lambda *a, **kw: {"shell": 0.1})
    assert B._evaluate(("bev", "tiny", "plain", 0))["ok"]
    monkeypatch.setattr(W, "legal_bins", lambda d, wmax, c=None: [False] * 32)
    wm_row = B._evaluate(("bev", "tiny", "plain", 0))
    assert not wm_row["ok"] and wm_row["reason"] == "codec:width_mask"
    monkeypatch.undo()

    # Select counts separate codec:* reasons in excluded_per_kind.
    rows = [
        _row("a", 0),
        _row("a", 1, ok=False, reason="codec:legality"),
        _row("a", 2, ok=False, reason="codec:width_mask"),
        _row("a", 3, ok=False, reason="codec:gate"),
    ]
    _, _, reasons = B.select(rows, {("a", "tiny", "varied"): 5}, set(), [])
    assert dict(reasons["a"]) == {"codec:legality": 1, "codec:width_mask": 1, "codec:gate": 1}


def test_topup_and_final_refuse_code_or_table_sha_mismatch(tmp_path):
    rows = [_row("a", 0)]
    (tmp_path / "candidates.jsonl").write_text(json.dumps(rows[0]) + "\n")
    (tmp_path / "canaries.jsonl").write_text(json.dumps(dict(_row("a", 99), canary="good")) + "\n")

    class A:
        out = str(tmp_path)
        drop = None
        workers = 1
        judge_raster = "torch"

    for bad_patch in ({"fields_sha256": "0" * 64}, {"code_sha256": {"polyzero/model/actions.py": "0" * 64}}):
        meta = _meta(tmp_path, {"a/tiny/varied": 1})
        meta.update(bad_patch)
        (tmp_path / "candidates_meta.json").write_text(json.dumps(meta))
        with pytest.raises(SystemExit, match="sha256 differs"):
            B.final(A())
        with pytest.raises(SystemExit, match="sha256 differs"):
            B.topup(A())


def _raise_raster_mismatch(job):
    from polyzero.render import raster
    raise raster.RasterMismatch(f"tampered buffer {job[:4]}")


def test_raster_mismatch_stops_worker_and_topup_with_job_named(monkeypatch, tmp_path):
    import multiprocessing as mp
    from types import SimpleNamespace
    from polyzero.render import raster

    # 1. _evaluate does NOT swallow RasterMismatch and names the job.
    B._init("torch")
    monkeypatch.setattr("polyzero.gen.generate", lambda *a: (_ for _ in ()).throw(raster.RasterMismatch("diff")))
    with pytest.raises(raster.RasterMismatch, match=r"\('rocket', 'tiny', 'plain', 7\)"):
        B._evaluate(("rocket", "tiny", "plain", 7))

    # 2. RasterMismatch survives transfer from a spawned worker with the job named.
    with mp.get_context("spawn").Pool(1) as pool:
        with pytest.raises(raster.RasterMismatch, match=r"\('rocket', 'tiny', 'plain', 7\)"):
            pool.map(_raise_raster_mismatch, [("rocket", "tiny", "plain", 7)])

    # 3. topup stops at once on RasterMismatch with job named.
    (tmp_path / "candidates.jsonl").write_text(json.dumps(_row("rocket", 0, p="varied")) + "\n")
    (tmp_path / "canaries.jsonl").write_text(json.dumps(dict(_row("rocket", 99, p="varied"), canary="good")) + "\n")
    (tmp_path / "candidates_meta.json").write_text(json.dumps(_meta(tmp_path, {"rocket/tiny/varied": 3})))

    class _InlinePool:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def imap_unordered(self, fn, jobs):
            return map(fn, jobs)

        def terminate(self):
            pass

    monkeypatch.setattr(B, "evaluate", _raise_raster_mismatch)
    monkeypatch.setattr(B.mp, "get_context", lambda _: SimpleNamespace(Pool=_InlinePool))
    with pytest.raises(raster.RasterMismatch, match=r"\('rocket', 'tiny', 'varied', 1\)"):
        B.topup(SimpleNamespace(out=str(tmp_path), drop=None, workers=1, judge_raster="torch"))


def test_shell_filter_rejects_above_90_and_flags_cells_above_5_percent(monkeypatch, tmp_path):
    from polyzero import ir
    B._init("torch")
    prog = ir.load(ROOT / "examples" / "crate.yaml")
    monkeypatch.setattr("polyzero.gen.generate", lambda *a: prog)
    monkeypatch.setattr("polyzero.judge.checks.check", lambda *a, **kw: [])

    # 0.90 passes, 0.901 is rejected with shell_filter.
    shell_val = [0.90]
    monkeypatch.setattr("polyzero.judge.hidden.measure", lambda *a, **kw: {"shell": shell_val[0]})
    assert B._evaluate(("crate", "tiny", "plain", 0))["ok"]
    shell_val[0] = 0.901
    rej = B._evaluate(("crate", "tiny", "plain", 0))
    assert not rej["ok"] and rej["reason"] == "shell_filter"

    # Per-cell rate and > 5% flagging in meta and manifest.
    rows = [_row("a", s, ok=False, reason="shell_filter") if s == 0 else _row("a", s) for s in range(10)]  # 10%
    rows += [_row("b", s, ok=False, reason="shell_filter") if s == 0 else _row("b", s) for s in range(20)]  # 5.0%
    (tmp_path / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "canaries.jsonl").write_text(json.dumps(dict(_row("a", 99), canary="good")) + "\n")
    (tmp_path / "candidates_meta.json").write_text(json.dumps(_meta(tmp_path, {"a/tiny/varied": 5, "b/tiny/varied": 5})))

    class A:
        out = str(tmp_path)
        drop = None

    B.final(A())
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["shell_filter"]["a/tiny/varied"] == {"rejected": 1, "total": 10, "rate": 0.1}
    assert man["shell_filter"]["b/tiny/varied"] == {"rejected": 1, "total": 20, "rate": 0.05}
    assert man["shell_filter_flagged"] == ["a/tiny/varied"]


def test_batch_restores_order_after_reversed_worker_results(monkeypatch):
    monkeypatch.setattr(B, "evaluate", lambda job: _row(job[0], job[3]))
    jobs = [("rocket", "tiny", "plain", seed) for seed in (2, 8, 5)]
    assert [row["seed"] for row in B.evaluate_batch(_Pool(), jobs)] == [2, 8, 5]


def test_batch_terminates_on_mismatch_before_waiting_for_an_earlier_job(monkeypatch):
    from polyzero.render import raster

    calls = []

    class Pool:
        def imap_unordered(self, fn, jobs):
            first, second = list(jobs)
            try:
                yield fn(second)
                yield fn(first)
            finally:
                calls.append("iterator closed")

        def imap(self, fn, jobs):
            return map(fn, jobs)

        def map(self, fn, jobs, chunksize=1):
            return list(self.imap(fn, jobs))

        def terminate(self):
            calls.append("terminated")

    def evaluate(job):
        calls.append(job[3])
        if job[3] == 1:
            _raise_raster_mismatch(job)
        return _row("rocket", 0)

    monkeypatch.setattr(B, "evaluate", evaluate)
    with pytest.raises(raster.RasterMismatch, match=r"plain', 1"):
        B.evaluate_batch(Pool(), [("rocket", "tiny", "plain", seed) for seed in (0, 1)])
    assert calls == [1, "iterator closed", "terminated"]


def test_candidate_completion_is_removed_first_and_published_last(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from polyzero import gen

    out = tmp_path
    record = out / "candidates_meta.json"
    rows = out / "candidates.jsonl"
    canaries = out / "canaries.jsonl"
    rows.write_text('{"old": "candidates"}\n')
    canaries.write_text('{"old": "canaries"}\n')
    record.write_text(json.dumps(_meta(out, {})))
    opts = SimpleNamespace(out=str(out), drop=None, train=12, held=0, over=1.0, allow_missing=False,
                           plain_probe=8, workers=1, judge_raster="torch", judge_hidden="numpy", kinds=None)
    assert B._completed_candidates(out)["quota"] == {}

    def interrupted():
        raise InterruptedError("before opening outputs")

    monkeypatch.setattr(gen, "registry", interrupted)
    with pytest.raises(InterruptedError, match="before opening outputs"):
        B.candidates(opts)
    assert rows.read_text() == '{"old": "candidates"}\n'
    assert canaries.read_text() == '{"old": "canaries"}\n'
    assert not record.exists()
    for stage in (B.topup, B.final):
        with pytest.raises(SystemExit, match="completion record"):
            stage(opts)

    class Pool(_Pool):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    monkeypatch.setattr(gen, "registry", lambda: {"a": object()})
    monkeypatch.setattr(B, "kinds_v1", lambda: ({"a": ("f", ["tiny"])}, {}))
    monkeypatch.setattr(B, "evaluate", lambda job: _row(job[0], job[3], p=job[2]))
    monkeypatch.setattr(B, "family_canaries", lambda *args: ([_row("a", 100)], []))
    monkeypatch.setattr(B.mp, "get_context", lambda _: SimpleNamespace(Pool=Pool))
    real_replace = B.os.replace

    def verify_last(src, dst):
        if dst == out / "candidates.progress.json":
            assert not record.exists()
            real_replace(src, dst)
            return
        assert dst == record and src != record
        assert not record.exists()
        meta = json.loads(src.read_text())
        assert meta["candidates_sha256"] == B.sha(rows)
        assert meta["canaries_sha256"] == B.sha(canaries)
        for stage in (B.topup, B.final):
            with pytest.raises(SystemExit, match="completion record"):
                stage(opts)
        replacements.append(dst)
        real_replace(src, dst)

    replacements = []
    monkeypatch.setattr(B.os, "replace", verify_last)
    B.candidates(opts)
    assert replacements == [record]
    assert B._completed_candidates(out)["quota"]
    for path in (rows, canaries):
        old = path.read_bytes()
        path.write_bytes(b" " + old)
        for stage in (B.final, B.topup):
            with pytest.raises(SystemExit, match=rf"{path.name} sha256 differs"):
                stage(opts)
        path.write_bytes(old)


def test_candidate_provenance_covers_width_and_judge_dependencies():
    shas = B._code_shas()
    for path in ("polyzero/model/samples.py", "polyzero/model/normal_form.py",
                 "polyzero/kernel/width_fit.py", "polyzero/kernel/build.py",
                 "polyzero/ir/validator.py", "polyzero/judge/checks.py", "polyzero/config.py", "polyzero/native.py"):
        assert shas[path] == B.sha(ROOT / path)


def test_two_pass_topup_matches_long_stream_and_evaluates_each_seed_once(monkeypatch):
    from collections import Counter

    def fake(job):
        kind, _, preset, seed = job
        # The repeated hashes belong to dropped rows, but still count as seen in the seed stream.
        return _row(kind, seed, p=preset, ok=kind == "a", h={3: "a0", 5: "a4"}.get(seed))

    monkeypatch.setattr(B, "evaluate", fake)
    stream = B.stream
    monkeypatch.setattr(B, "stream", lambda *args, **kwargs: stream(
        *args, **kwargs, chunk=lambda *_: 1))  # No speculative jobs past the end of a segment.
    a, b = ("a", "tiny", "varied"), ("b", "tiny", "varied")
    quota = {a: 3, b: 1}

    def build(pool, to_cap=False):
        rows = []
        for cell, n in quota.items():
            segment, _ = B.stream(pool, cell, 0, 5 * n if to_cap else n, 5 * n, print)
            rows.extend(dict(r, role="train") for r in segment)
        return rows

    pool = _Pool()
    short = build(pool)
    d1 = {a + (0,)}
    first = B.topup_rows(pool, short, quota, d1, [])
    assert {r["seed"] for r in first if r["ok"]} == {4}
    d2 = {a + (1,), a + (4,)}  # One candidate and one pass-one survivor.
    second = B.topup_rows(pool, short + first, quota, d1 | d2, [])
    rows = short + first + second
    long_rows = build(_Pool(), to_cap=True)
    got, taken, _ = B.select(rows, quota, d1 | d2, [])
    expected, expected_taken, _ = B.select(long_rows, quota, d1 | d2, [])
    assert got == expected and taken == expected_taken
    assert [r["seed"] for r in got] == [2, 6, 7]
    long_by_id = {(r["kind"], r["seed"]): r for r in long_rows}
    assert all(long_by_id[(r["kind"], r["seed"])] == r for r in rows)
    for kind, _, _ in quota:
        seeds = [r["seed"] for r in rows if r["kind"] == kind]
        assert seeds == list(range(len(seeds)))
    assert Counter(pool.jobs) == Counter((r["kind"], r["budget"], r["preset"], r["seed"]) for r in rows)
