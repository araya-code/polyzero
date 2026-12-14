"""D52 O2 raster keys (advisor 15 Dec, Q1): the Rust key buffer (polyzero.native.raster_keys) gives the torch leaf
raster (scripts/nano_spike_v1.rasterise_many) byte for byte: torch.equal on depth and triangle ids, on the
test_raster_identity edge cases (every bucket, both windings, off-screen, zero-area, collinear, slivers, vertices on
pixel centres, depth ties), on padded batches of different-size children, and the control arm on small soups."""
import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from helpers import CFG
from polyzero import ir, native
from polyzero.kernel import build
from polyzero.render import camera_rig, frame, triangle_soup

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("nano_spike_v1", ROOT / "scripts" / "nano_spike_v1.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)
EXAMPLES = sorted((ROOT / "examples").glob("*.yaml"))
rust = pytest.mark.skipif(native.lib() is None, reason=f"native library refused: {native.why_not()}")


def check(soups, res, views=None, cfg=CFG, arm=True):
    if views is None:
        c, r = frame(np.concatenate([s["verts"].reshape(-1, 3) for s in soups]))
        views = camera_rig(cfg, c, r)
    a = S.rasterise_many(soups, views, res, cfg, stacked=True, native=False)
    b = S.rasterise_many(soups, views, res, cfg, stacked=True, native=arm)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def random_soup(rng):
    k = int(rng.integers(20, 300))
    tri = rng.normal(size=(k, 1, 3)) * rng.choice([0.3, 1, 3]) + rng.normal(size=(k, 3, 3)) * rng.choice(
        [1e-4, 0.01, 0.1, 1.0, 4.0], size=(k, 1, 1))
    m = rng.random(k) < 0.15
    tri[m, 2] = tri[m, 0] + (tri[m, 1] - tri[m, 0]) * rng.random((m.sum(), 1))  # collinear
    z = rng.random(k) < 0.1
    tri[z, 1] = tri[z, 0]  # zero area
    s = rng.random(k) < 0.1
    tri[s, 2] = tri[s, 0] + (tri[s, 1] - tri[s, 0]) * 0.5 + 1e-7  # slivers
    flip = rng.random(k) < 0.5
    tri[flip] = tri[flip][:, ::-1]  # both windings
    return {"verts": tri.astype(np.float64)}


@rust
@pytest.mark.parametrize("seed", range(12))
def test_random_soups(seed):
    rng = np.random.default_rng(seed)
    soups = [random_soup(rng) for _ in range(int(rng.integers(1, 6)))]  # padded batch: children of different sizes
    c, r = frame(np.concatenate([s["verts"].reshape(-1, 3) for s in soups]))
    views = camera_rig(CFG, c, r * 0.5)  # half the frame: partly / fully off-screen triangles
    check(soups, int(rng.choice([16, 37, 64, 128, 200])), views=views)


@rust
def test_pixel_centre_vertices_and_depth_ties():
    sq = np.array([[[-1, -1, 0], [1, -1, 0], [1, 1, 0]], [[-1, -1, 0], [1, 1, 0], [-1, 1, 0]]], float)
    soup = {"verts": np.concatenate([sq, sq, sq + [0, 0, 0.5], sq[:, ::-1]])}
    for res in (8, 16, 33):
        check([soup, {"verts": sq}], res)


@rust
@pytest.mark.parametrize("chunk", [1, 7])
def test_torch_small_chunks(chunk):
    """The torch side with tiny chunks (many chunks, empty ones) still equals the native buffer."""
    cfg = copy.deepcopy(CFG)
    cfg["render"]["chunk_elements"] = chunk
    rng = np.random.default_rng(chunk)
    tri = rng.normal(size=(40, 3, 3))
    tri[:10] = tri[:10] * 1e-6  # sub-pixel: windows with no pixel centre inside
    check([{"verts": tri}], 48, cfg=cfg)


@rust
@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_examples_per_part(path):
    parts = build(ir.load(path), CFG)
    soup = triangle_soup(parts)
    names = np.array([parts[i].name.partition(S.MIRROR_TAG)[0] for i in soup["part"]])
    kids = [S.sub(soup, names == n) for n in dict.fromkeys(names.tolist())]
    c, r = frame(soup["verts"].reshape(-1, 3))
    views = camera_rig(CFG, c, r)
    for res, nv in ((64, 4), (64, 6), (101, 4)):
        for s0 in range(0, len(kids), 16):
            check(kids[s0:s0 + 16], res, views=views[:nv])


@pytest.mark.parametrize("seed", range(3))
def test_scalar_control_arm(seed):
    """The pure-Python control arm's key buffer equals torch too (small soups: it is slow by design)."""
    rng = np.random.default_rng(100 + seed)
    soup = random_soup(rng)
    soup["verts"] = soup["verts"][:40]
    check([soup, {"verts": soup["verts"][:7]}], 24, arm="scalar")
