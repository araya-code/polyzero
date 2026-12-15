"""Step-7 change 5: committed-only canvas and open-part features, one function each for precompute and search."""
from pathlib import Path

import numpy as np
import pytest

from polyzero import ir
from polyzero.config import load_config
from polyzero.ir.schema import Program
from polyzero.kernel import build
from polyzero.model.normal_form import part_order
from polyzero.model.part_features import part_features
from polyzero.model.state import committed, open_part_features, state_canvas
from polyzero.render import frame

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config()
EXAMPLES = sorted((ROOT / "examples").glob("[0-9a-z]*.yaml"))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_the_canvas_of_committed_parts_is_byte_identical_to_building_the_prefix(path):
    prog = ir.load(path)
    full = build(prog, CFG)
    centre, radius = frame(np.concatenate([m.mesh.verts for m in full]))
    order = part_order(prog, CFG)
    by = {p.name: p for p in prog.parts}
    assert not state_canvas([], centre, radius, CFG).any()
    for n in range(1, len(order) + 1):
        a = state_canvas(committed(full, order[:n]), centre, radius, CFG)
        prefix = Program(prog.object, prog.polyir_version, prog.palette, prog.budget, [by[x] for x in order[:n]])
        b = state_canvas(build(prefix, CFG), centre, radius, CFG)
        assert a.dtype == np.uint8 and a.shape == (4, 64, 64)
        assert np.array_equal(a, b), (path.stem, n)
    assert set(np.unique(a)) - {0} <= {p.color + 1 for p in prog.parts}


@pytest.mark.parametrize("path", EXAMPLES[:3], ids=lambda p: p.stem)
def test_open_part_features_match_the_posed_part_in_its_own_frame(path):
    prog = ir.load(path)
    full = build(prog, CFG)
    allv = np.concatenate([m.mesh.verts for m in full])
    d = float(np.linalg.norm(allv.max(0) - allv.min(0)))
    f, _, _ = part_features(prog, full)
    for i, part in enumerate(prog.parts):
        ops = part.ops[:-1] if part.ops[-1].kind == "xform" else part.ops
        g = open_part_features(part, ops, d, prog.palette, prog.budget, CFG)
        assert g[48] == 1.0 and g[49] == 0.0
        assert np.allclose(g[15:18], f[i, 15:18], atol=1e-9), (path.stem, part.name)
        assert np.array_equal(g[21:28], f[i, 21:28])
        g0 = open_part_features(part, ops[:1], d, prog.palette, prog.budget, CFG)  # the prim alone
        assert g0[48] == 1.0 and g0[49] == 0.0


def test_an_open_part_that_does_not_build_is_flagged():
    prog = ir.load(EXAMPLES[0])
    part = prog.parts[0]
    from polyzero.ir.schema import Op
    bad = [part.ops[0], Op("bevel", {"edges": "all", "width": 1e6, "segments": 1})]
    g = open_part_features(part, bad, 1.0, prog.palette, prog.budget, CFG)
    assert g[48] == 1.0 and (g[49] == 1.0 or g[15:18].any())
