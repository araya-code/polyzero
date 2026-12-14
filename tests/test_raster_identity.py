"""D44(10): the covered-pixels rasteriser is byte-identical (torch.equal on depth and ids) to the frozen window-wide
version (tests/raster_old.py, as at tag m1.8-gate). The numpy oracle in test_render is tolerance-only and cannot
prove this."""
import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from helpers import CFG
from polyzero import ir
from polyzero.kernel import build
from polyzero.render import camera_rig, frame, rasterise, triangle_soup
from raster_old import rasterise as rasterise_old

CPU = torch.device("cpu")
EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.yaml"))


def same(soup, res, cfg=CFG, views=None):
    if views is None:
        c, r = frame(soup["verts"].reshape(-1, 3))
        views = camera_rig(cfg, c, r)
    assert len(views) >= 3  # nv >= 3: the cross-view (vh) indexing is exercised
    d0, t0 = rasterise_old(soup, views, res, cfg, CPU)
    d1, t1 = rasterise(soup, views, res, cfg, CPU)
    assert torch.equal(d0, d1) and torch.equal(t0, t1)
    return t1


@pytest.mark.parametrize("path", EXAMPLES[:3], ids=lambda p: p.stem)
@pytest.mark.parametrize("res", [64, 101])  # 101: not a multiple of any bucket size
def test_examples_identical(path, res):
    same(triangle_soup(build(ir.load(path), CFG)), res)


@pytest.mark.parametrize("seed", range(12))
def test_random_soups_identical(seed):
    """Every bucket (tiny .. full-image), both windings, off-screen, zero-area, collinear and sliver triangles."""
    rng = np.random.default_rng(seed)
    k = int(rng.integers(20, 300))
    tri = rng.normal(size=(k, 1, 3)) * rng.choice([0.3, 1, 3]) + rng.normal(size=(k, 3, 3)) * rng.choice(
        [1e-4, 0.01, 0.1, 1.0, 4.0], size=(k, 1, 1))
    m = rng.random(k) < 0.15
    tri[m, 2] = tri[m, 0] + (tri[m, 1] - tri[m, 0]) * rng.random((m.sum(), 1))  # collinear
    z = rng.random(k) < 0.1
    tri[z, 1] = tri[z, 0]  # zero area
    s = rng.random(k) < 0.1
    tri[s, 2] = tri[s, 0] + (tri[s, 1] - tri[s, 0]) * 0.5 + 1e-7  # slivers (sub-eps / near-zero area)
    flip = rng.random(k) < 0.5
    tri[flip] = tri[flip][:, ::-1]  # both winding signs
    soup = {"verts": tri.astype(np.float64)}
    c, r = frame(soup["verts"].reshape(-1, 3))
    views = camera_rig(CFG, c, r * 0.5)  # half the frame: many triangles partly or fully off-screen
    same(soup, int(rng.choice([16, 37, 64, 128, 200])), views=views)


@pytest.mark.parametrize("chunk", [1, 7, 1000])
def test_small_chunks_identical(chunk):
    """chunk_elements small: step = 1 and many chunks, including chunks with no covered pixel (the continue path)."""
    cfg = copy.deepcopy(CFG)
    cfg["render"]["chunk_elements"] = chunk
    rng = np.random.default_rng(chunk)
    tri = rng.normal(size=(40, 3, 3))
    tri[:10] = tri[:10] * 1e-6  # sub-pixel triangles: windows with no pixel centre inside
    same({"verts": tri}, 48, cfg)


def test_pixel_centre_vertices_and_depth_ties():
    """Vertices on pixel centres (edge functions exactly 0) and two coplanar copies of a quad (equal depth, the min
    falls back to the lower triangle id)."""
    sq = np.array([[[-1, -1, 0], [1, -1, 0], [1, 1, 0]], [[-1, -1, 0], [1, 1, 0], [-1, 1, 0]]], float)
    soup = {"verts": np.concatenate([sq, sq, sq + [0, 0, 0.5], sq[:, ::-1]])}
    for res in (8, 16, 33):
        same(soup, res)
