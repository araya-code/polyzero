"""D52 9(i) exception (advisor 15 Dec, docs/m2/step6/dataset_throughput.md ruling Q1): render.raster's native /
both backends. Refused outside scripts/build_dataset_v0.py; byte-equal to the torch reference at the Judge's own
settings (hidden: 512 px, views_for with the low orbit; soft: the rig at judge.res); "both" raises on any difference."""
import numpy as np
import pytest
import torch

from helpers import CFG
from polyzero import ir, native
from polyzero.judge import hidden as H
from polyzero.judge.checks import check
from polyzero.kernel import build
from polyzero.render import camera_rig, frame, raster, triangle_soup
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("[0-9a-z]*.yaml"))
rust = pytest.mark.skipif(native.lib() is None, reason=f"native library refused: {native.why_not()}")
CPU = torch.device("cpu")


@pytest.fixture
def allowed(monkeypatch):
    monkeypatch.setattr(raster, "_caller_ok", lambda: True)
    yield
    raster._BACKEND = "torch"


def _with(name, soup, views, res):
    raster.set_backend(name)
    try:
        return raster.rasterise(soup, views, res, CFG, CPU)
    finally:
        raster._BACKEND = "torch"


def test_the_default_is_torch_and_other_callers_are_refused():
    assert raster.backend() == "torch"
    for name in ("native", "both"):
        with pytest.raises(PermissionError):
            raster.set_backend(name)
    assert raster.backend() == "torch"
    with pytest.raises(ValueError):
        raster.set_backend("rust")


def test_only_the_two_named_scripts_may_leave_torch(monkeypatch):
    import sys
    main = sys.modules["__main__"]
    for path, ok in (("/r/scripts/build_dataset_v0.py", True), ("/r/scripts/raster_judge_equiv.py", True),
                     ("/r/scripts/judge_m2.py", False), ("/r/other/build_dataset_v0.py", False),
                     ("/r/scripts/build_dataset_v1.py", False)):
        monkeypatch.setattr(main, "__file__", path, raising=False)
        assert raster._caller_ok() is ok, path
    monkeypatch.delattr(main, "__file__", raising=False)
    assert raster._caller_ok() is False


def test_a_missing_library_is_refused_not_a_silent_fallback(allowed, monkeypatch):
    monkeypatch.setattr(native, "lib", lambda: None)
    with pytest.raises(RuntimeError):
        raster.set_backend("native")
    assert raster.backend() == "torch"


@rust
def test_the_native_backend_refuses_a_gpu_device(allowed):
    soup = triangle_soup(build(ir.load(EXAMPLES[0]), CFG))
    raster.set_backend("native")
    with pytest.raises(RuntimeError):
        raster.rasterise(soup, camera_rig(CFG, *frame(soup["verts"].reshape(-1, 3))), 64, CFG, torch.device("cuda"))


@rust
@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_native_equals_torch_at_the_judge_settings(allowed, path):
    prog = ir.load(path)
    parts = build(prog, CFG)
    soup = triangle_soup(parts)
    for views, res in ((H.views_for(soup, CFG), CFG["hidden"]["res"]),
                       (camera_rig(CFG, *frame(soup["verts"].reshape(-1, 3))), CFG["judge"]["res"])):
        ref = raster.rasterise(soup, views, res, CFG, CPU)
        for name in ("native", "both"):
            got = _with(name, soup, views, res)
            assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])
    want = [f.code for f in check(parts, prog, CFG)]
    raster.set_backend("native")
    assert [f.code for f in check(parts, prog, CFG)] == want


@rust
@pytest.mark.parametrize("seed", range(8))
def test_native_equals_torch_on_edge_case_soups_at_512(allowed, seed):
    import importlib.util
    spec = importlib.util.spec_from_file_location("trn", ROOT / "tests" / "test_raster_native.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    soup = m.random_soup(np.random.default_rng(100 + seed))
    c, r = frame(soup["verts"].reshape(-1, 3))
    views = camera_rig(CFG, c, r * 0.5)
    ref = raster.rasterise(soup, views, 512, CFG, CPU)
    got = _with("native", soup, views, 512)
    assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])


@rust
def test_both_raises_on_a_tampered_buffer(allowed, monkeypatch):
    soup = triangle_soup(build(ir.load(EXAMPLES[0]), CFG))
    views = camera_rig(CFG, *frame(soup["verts"].reshape(-1, 3)))
    real = raster._native_keys

    def tampered(*a):
        b = real(*a).clone()
        b[int(torch.nonzero(b != torch.iinfo(torch.int64).max)[0])] -= 1
        return b
    monkeypatch.setattr(raster, "_native_keys", tampered)
    with pytest.raises(raster.RasterMismatch):
        _with("both", soup, views, 64)
