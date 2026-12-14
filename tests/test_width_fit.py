"""D52 O1 closed-form w_max (kernel.width_fit), against the real kernel ops (advisor review changes 3-4).

For each (mesh, selection): the real op builds at w_max and at every probe width in (0, w_max] (every 1/32 step, plus
the extremes), and fails just above w_max (tightness; a looser w_max would only make the mask more conservative, so
tightness is checked where the closed form claims it). Corpus-wide: scripts/o1_wmax_check.py (11,831 ops, 100 %).
"""
import math

import numpy as np
import pytest

from helpers import CFG, prim
from polyzero.kernel import ops, prims, selectors
from polyzero.kernel.mesh import KernelError
from polyzero.kernel.width_fit import REL_MARGIN, op_wmax

PRIMS = {
    "box": prim(size=(1.0, 0.6, 0.4)),
    "thin_box": prim(size=(0.02, 0.3, 1.0)),
    "cyl8": prim("cyl", size=(0.5, 0.5, 1.0), segments=8),
    "cyl16": prim("cyl", size=(0.3, 0.3, 0.2), segments=16),
    "cone": prim("cone", size=(0.6, 0.6, 1.0), segments=6),
    "wedge": prim("wedge", size=(1.0, 0.5, 0.7)),
    "uvsphere": prim("uvsphere", size=(0.5, 0.5, 0.5), segments=8, rings=4),
    "icosphere": prim("icosphere", size=(1, 1, 1), subdiv=1),
}
FACES = ["top", "bottom", "side", "side_+x", "all"]
EDGES = ["all", "top_ring", "bottom_ring", "ring_1"]


def mesh_of(name):
    return prims.make(PRIMS[name]["prim"]).finalize(CFG["planar_tol_m"])


def run(mesh, kind, selector, w, segments=1):
    if kind == "bevel":
        chosen = selectors.edges(mesh, selector, CFG)
        return ops.bevel(mesh, chosen, w, segments, CFG)
    chosen = selectors.faces(mesh, selector, CFG)
    return ops.inset(mesh, chosen, w)


def builds(mesh, kind, selector, w, segments=1):
    try:
        run(mesh, kind, selector, w, segments)
        return True
    except KernelError:
        return False


CASES = [(p, "inset", s) for p in PRIMS for s in FACES] + [(p, "bevel", s) for p in PRIMS for s in EDGES]


@pytest.mark.parametrize("name,kind,selector", CASES, ids=[f"{a}-{b}-{c}" for a, b, c in CASES])
def test_wmax_against_the_real_op(name, kind, selector):
    mesh = mesh_of(name)
    wmax, info = op_wmax(mesh, kind, selector, CFG)
    try:
        run(mesh, kind, selector, 1e-4)
        small_ok = True
    except KernelError as e:
        small_ok = e.code
    if wmax is None:  # empty selection or a width-independent failure: the op fails at every width
        assert small_ok is not True and ("empty" in info or "raise" in info)
        return
    assert small_ok is True or wmax < 1e-4
    assert math.isfinite(wmax) and wmax > 0
    segs = (1, 2) if kind == "bevel" else (1,)
    for seg in segs:
        for w in [wmax * k / 32 for k in range(1, 33)] + [wmax * 1e-6, wmax]:
            assert builds(mesh, kind, selector, w, seg), (w, wmax, seg)
    if not info.get("planar_bisect"):
        assert not builds(mesh, kind, selector, wmax * (1 + 1e-3) / (1 - REL_MARGIN))


def test_inset_wmax_of_a_square_is_half_its_side():
    mesh = prims.make({"type": "box", "size": [1.0, 1.0, 1.0]}).finalize(CFG["planar_tol_m"])
    wmax, _ = op_wmax(mesh, "inset", "top", CFG)
    assert wmax == pytest.approx(0.5, rel=1e-5) and wmax < 0.5


def test_empty_selection_gives_none():
    assert op_wmax(mesh_of("cone"), "inset", "top", CFG) == (None, {"empty": 1})
    assert op_wmax(mesh_of("box"), "bevel", "ring_5", CFG) == (None, {"empty": 1})


def test_wmax_is_deterministic():
    m = mesh_of("icosphere")
    assert op_wmax(m, "bevel", "ring_1", CFG) == op_wmax(m, "bevel", "ring_1", CFG)
    assert np.isfinite(op_wmax(m, "inset", "all", CFG)[0])


def _side_extruded_box():
    """Box with its side faces extruded one by one: a top-ring bevel bends 20 quads, so w_max comes from the
    planarity bisection (the real op raises "face would bend" just above it)."""
    from polyzero.ir.schema import Op
    from polyzero.kernel.build import apply as kernel_apply
    box = mesh_of("box")
    op = Op("extrude", {"faces": "side", "distance": 0.1, "inset": 0.02, "mode": "individual"})
    return kernel_apply(box, op, CFG).finalize(CFG["planar_tol_m"])


def _bevel_contexts():
    for name in PRIMS:
        for sel in EDGES:
            yield name, mesh_of(name), sel
    bent = _side_extruded_box()
    for sel in EDGES:
        yield "box+side_extrude", bent, sel


def test_planarity_wmax_is_tight_against_the_real_bevel():
    from polyzero.model import width_mask as M
    mesh = _side_extruded_box()
    wmax, info = op_wmax(mesh, "bevel", "top_ring", CFG, M.top_width(1.0), M.edges(1.0))
    assert info["planar_bisect"] == 1 and info["planar_faces"] > 0
    for seg in (1, 2):
        assert builds(mesh, "bevel", "top_ring", wmax, seg)
        assert not builds(mesh, "bevel", "top_ring", wmax * (1 + 1e-3), seg)


def test_vector_planarity_equals_the_scalar_path():
    """bevel_wmax(vector=True) is a speed change of the planarity check: the same (w_max, info) bit for bit."""
    from polyzero.model import width_mask as M
    planar = 0
    for d in (0.3, 1.0, 3.0):
        for name, mesh, sel in _bevel_contexts():
            args = (mesh, "bevel", sel, CFG, M.top_width(d), M.edges(d))
            got = op_wmax(*args)
            assert got == op_wmax(*args, vector=False), (name, sel, d)
            planar += bool(got[1].get("planar_faces"))
    assert planar > 0  # the planarity path itself was exercised
