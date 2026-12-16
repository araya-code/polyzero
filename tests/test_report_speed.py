"""D56: exact geometry helpers and native generator reports."""

import json
import sys

import numpy as np
import pytest

from polyzero import native
from polyzero.gen import GenError, generate, judge_fast, report
from polyzero.gen.grammar import config
from polyzero.judge import hidden
from polyzero.judge.checks import check
from polyzero.kernel import build
from polyzero.render import raster, triangle_soup

rust = pytest.mark.skipif(native.lib() is None, reason=f"native library refused: {native.why_not()}")


@pytest.fixture
def report_context(monkeypatch):
    monkeypatch.setattr(sys.modules["__main__"], "__file__", report.__file__, raising=False)
    report._init()
    yield
    report._init()


def _measure_bytes(value):
    return json.dumps(value, sort_keys=True).encode()


@rust
def test_native_geometry_matches_reference_at_boundaries():
    weld = config()["weld_distance_m"]
    triangle = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    triangles = np.array([triangle, triangle[::-1], triangle * 0, triangle[[0, 1, 1]], triangle])
    points = np.array([
        [0., 0., 0.], [.5, .5, 0.], [.25, .25, 0.], [.25, -.0001, 0.],
        [.25, .25, np.nextafter(weld, 0.)], [.25, .25, weld],
        [.25, .25, np.nextafter(weld, np.inf)], [.25, .25, -weld],
        [.25, .25, 1e-16], [.25, .25, -1e-16],
    ])
    for tri in (triangles, triangles[:1]):
        dist, overlap = hidden._distances(points, tri, overlap=True)
        actual, actual_overlap = judge_fast._native_distances(points, tri, overlap=True)
        assert actual.tobytes() == dist.tobytes()
        assert actual_overlap.tobytes() == overlap.tobytes()
        assert judge_fast._native_winding(points, tri).tobytes() == hidden._winding(points, tri).tobytes()

    # Two coincident open faces take the winding from nearly one to zero as the point moves away.
    # Find adjacent representable heights whose reference classifications straddle the threshold.
    coincident = np.repeat(triangles[1:2], 2, axis=0)
    low, high = 0., 2.
    for _ in range(64):
        z = (low + high) / 2
        if hidden._winding(np.array([[.25, .25, z]]), coincident)[0] > 0.5:
            low = z
        else:
            high = z
    probes = np.array([[.25, .25, low], [.25, .25, high]])
    want = hidden._winding(probes, coincident)
    assert (want > 0.5).tolist() == [True, False]
    assert judge_fast._native_winding(probes, coincident).tobytes() == want.tobytes()


@rust
@pytest.mark.parametrize("scale", [1., 1e-100, 1e20])
def test_native_geometry_matches_random_reference(scale):
    rng = np.random.default_rng(51)
    points = rng.normal(size=(41, 3)) * scale
    tris = rng.normal(size=(67, 3, 3)) * scale
    distance, overlap = hidden._distances(points, tris, True)
    got, got_overlap = judge_fast._native_distances(points, tris, True)
    assert got.tobytes() == distance.tobytes()
    assert got_overlap.tobytes() == overlap.tobytes()
    assert judge_fast._native_winding(points, tris).tobytes() == hidden._winding(points, tris).tobytes()


@rust
def test_hidden_backend_restores_originals_and_falls_back(report_context):
    names = ("_distances", "_distance", "_winding", "visible_points")
    originals = {name: getattr(hidden, name) for name in names}
    # Float32 exercises the fallback while the module attributes still point at the fast helpers.
    points = np.array([[.25, .25, .1]], dtype=np.float32)
    tri = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]], dtype=np.float32)
    winding = hidden._winding(points, tri)
    distance = hidden._distance(points, tri)
    distances = hidden._distances(points, tri)
    judge_fast.set_backend("native")
    assert all(getattr(hidden, name) is not fn for name, fn in originals.items())
    assert hidden._winding(points, tri).tobytes() == winding.tobytes()
    assert hidden._distance(points, tri).tobytes() == distance.tobytes()
    assert hidden._distances(points, tri).tobytes() == distances.tobytes()
    judge_fast.set_backend("numpy")
    assert all(getattr(hidden, name) is fn for name, fn in originals.items())


@rust
@pytest.mark.parametrize(("kind", "budget"), [
    ("rocket", "medium"), ("fence_section", "small"), ("pine_tree", "small"), ("shield", "small"),
])
def test_point_visibility_matches_frozen_rule(report_context, monkeypatch, kind, budget):
    cfg = config()
    parts = build(generate(kind, budget, "varied", 0, cfg), cfg)
    soup = triangle_soup(parts)
    views = hidden.views_for(soup, cfg)
    res = cfg["hidden"]["res"]
    shell = hidden.shells(soup, cfg["weld_distance_m"])
    points, owner = hidden.sample_points(soup["verts"], views[0]["half"] / cfg["render"]["frame_margin"],
                                         cfg["hidden"])
    raster.set_backend("native")
    buffers = hidden.rasterise(soup, views, res, cfg)
    monkeypatch.setattr(hidden, "rasterise", lambda *_args: buffers)
    args = (soup, points, owner, shell, views, res, cfg)
    reference = hidden.visible_points(*args)
    judge_fast.set_backend("native")
    assert hidden.visible_points(*args).tobytes() == reference.tobytes()


def test_report_and_dataset_record_all_judge_calls(report_context, monkeypatch):
    from scripts import build_dataset_v0 as dataset

    dataset._init()
    observed = {}
    run = judge_fast._run

    def audit(evaluate_row, job):
        row, measures = run(evaluate_row, job)
        observed[evaluate_row] = measures
        return row, measures

    monkeypatch.setattr(judge_fast, "_run", audit)
    job = ("fence_section", "tiny", "plain", 0)
    row, _ = report._evaluate_job(job)
    assert row["yielded"] and row["codec"]["gates"]
    assert len(observed[report._report_row]) == 2
    wrapper = hidden.measure
    assert dataset.evaluate(job)["ok"]
    assert len(observed[dataset._evaluate]) == 3
    assert hidden.measure is wrapper


@rust
@pytest.mark.slow
@pytest.mark.parametrize(("kind", "budget", "preset"), [c for c in report._cells() if c[2] != "plain"])
def test_registered_geometry_bytes(report_context, kind, budget, preset):
    # Both geometry paths receive the same raster here. Raster equivalence is checked separately.
    raster.set_backend("native")
    cfg = config()
    checked = 0
    for seed in range(12):
        try:
            prog = generate(kind, budget, preset, seed, cfg)
        except GenError:
            continue
        parts = build(prog, cfg)
        try:
            judge_fast.set_backend("numpy")
            with judge_fast.collect_measures() as want:
                ref = check(parts, prog, cfg)
            judge_fast.set_backend("native")
            with judge_fast.collect_measures() as got:
                result = check(parts, prog, cfg)
            assert result == ref, seed
            assert len(want) == len(got) == 1
            assert _measure_bytes(got[0]) == _measure_bytes(want[0]), seed
        finally:
            judge_fast.set_backend("numpy")
        checked += 1
        if checked == 3:
            break
    assert checked == 3


@rust
@pytest.mark.slow
@pytest.mark.parametrize("cell", report._cells(["fence_section", "treasure_chest"]), ids="-".join)
def test_report_rows_match_through_both_judges(report_context, cell):
    for seed in range(10):
        job = (*cell, seed)
        report._init()
        ref, _ = report._evaluate_job(job)
        report._init("native", "native")
        row, _ = report._evaluate_job(job)
        del ref["gen_s"], row["gen_s"]
        assert _measure_bytes(row) == _measure_bytes(ref), job


def test_other_main_scripts_cannot_enable_hidden(monkeypatch):
    assert judge_fast.backend() == "numpy"
    for path in ("scripts/value_labels.py", "/other/scripts/build_dataset_v0.py", "/other/polyzero/gen/report.py"):
        monkeypatch.setattr(sys.modules["__main__"], "__file__", path, raising=False)
        with pytest.raises(PermissionError, match="polyzero.gen.report"):
            judge_fast.set_backend("native")


def test_report_requires_native_raster_with_native_hidden(report_context, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(report.mp, "get_context", lambda _: pytest.fail("hidden-only mode reached worker setup"))
    with pytest.raises(SystemExit) as error:
        report.main(["--judge-hidden", "native", "--out", str(tmp_path)])
    assert error.value.code == 2
    assert "--judge-hidden native requires --judge-raster native" in capsys.readouterr().err
    assert not (tmp_path / "report.json").exists()


@rust
def test_report_refuses_stale_library(report_context, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(native, "_TRIED", False)
    monkeypatch.setattr(native, "_LIB", None)
    monkeypatch.setattr(native, "_WHY", None)
    monkeypatch.setattr(native, "source_hash", lambda: 0)
    with pytest.raises(RuntimeError, match="stale library"):
        judge_fast.set_backend("native")
    with pytest.raises(SystemExit) as error:
        report.main(["--judge-raster", "native", "--out", str(tmp_path)])
    assert error.value.code == 1
    assert "stale library" in capsys.readouterr().err
    assert judge_fast.backend() == "numpy"
    assert raster.backend() == "torch"
    assert not (tmp_path / "report.json").exists()


@rust
@pytest.mark.parametrize("mode", ["hash", "near_limit", "none"])
def test_report_crosscheck_triggers_and_compares_rows(report_context, monkeypatch, mode):
    report._init("native", "native")
    job = ("fence_section", "tiny", "varied", 0)
    monkeypatch.setattr(judge_fast, "xcheck_by_job", lambda _: mode == "hash")
    calls = []

    def evaluate(_job):
        calls.append((raster.backend(), judge_fast.backend()))
        cfg = config()["hidden"]
        judge_fast.record_measure({
            "enclosed_area": 0.0, "shell": cfg["max_shell_fraction"] * .95 if mode == "near_limit" else 0.,
            "coincident_shell": 0.0, "overlap": 0.0,
        })
        return {"yielded": True, "gen_s": len(calls)}

    monkeypatch.setattr(report, "evaluate", evaluate)
    _, reason = report._evaluate_job(job)
    fast, both = ("native", "native"), ("both", "numpy")
    assert reason == (None if mode == "none" else mode)
    assert calls == {"hash": [both, fast], "near_limit": [fast, both], "none": [fast]}[mode]

    if mode != "none":
        def changed(job):
            return dict(evaluate(job), tris=1 if raster.backend() == "native" else 2)

        monkeypatch.setattr(report, "evaluate", changed)
        with pytest.raises(raster.RasterMismatch, match="row differs"):
            report._evaluate_job(job)
        assert (raster.backend(), judge_fast.backend()) == fast

        def changed_measure(job):
            row = evaluate(job)
            judge_fast.record_measure({"backend": judge_fast.backend()})
            return row

        monkeypatch.setattr(report, "evaluate", changed_measure)
        with pytest.raises(raster.RasterMismatch, match="hidden measures differ"):
            report._evaluate_job(job)


@rust
def test_report_main_voids_a_mismatched_worker(report_context, monkeypatch, tmp_path, capsys):
    class Pool:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def imap_unordered(self, *args, **kwargs):
            raise raster.RasterMismatch("native != torch raster")

    class Context:
        def Pool(self, *args, **kwargs):
            return Pool()

    monkeypatch.setattr(report.mp, "get_context", lambda _: Context())
    with pytest.raises(SystemExit) as error:
        report.main(["--judge-raster", "native", "--out", str(tmp_path)])
    assert error.value.code == 1
    assert "report void: native != torch raster" in capsys.readouterr().err
    assert not (tmp_path / "rows.jsonl").exists()
    assert not (tmp_path / "report.json").exists()


def test_codec_raster_mismatch_aborts_the_job(report_context, monkeypatch):
    from polyzero.bench import target_features
    from polyzero.judge import checks

    def broken_raster(*args):
        raise raster.RasterMismatch("decoded silhouette")

    monkeypatch.setattr(checks, "check", lambda *args: [])
    monkeypatch.setattr(target_features, "features", lambda *args: {
        "tilted": False, "hole_views": 0, "small_colours": False, "thin": False, "selfsim": 0.,
    })
    monkeypatch.setattr(report, "silhouettes", broken_raster)
    with pytest.raises(raster.RasterMismatch, match="decoded silhouette"):
        report.evaluate(("fence_section", "tiny", "plain", 0))
