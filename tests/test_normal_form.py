"""actions_v1 normal form (polyzero/model/normal_form.py): measured 13 Dec on the 45 and the 7.
strict (plan as written) expresses 38/45 + 5/7; relaxed (one pre-array xform) expresses all 52."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from polyzero import ir
from polyzero.config import load_config
from polyzero.gen import registry
from polyzero.kernel import build
from polyzero.kernel.ops import rotation
from polyzero.model import normal_form as NF
from scripts.codec_bakeoff import _load, sources

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config()


def test_euler_inverts_rotation():
    rng = np.random.default_rng(0)
    for a in list(rng.uniform(-180, 180, (500, 3))) + [[0, 90, 0], [10, -90, 40], [0, 0, 180]]:
        assert np.abs(rotation(NF.euler(rotation(a))) - rotation(a)).max() < 1e-9


def _ring(ops_after_prim):
    return ir.from_dict({"object": "t", "polyir_version": 1, "palette": ["#FFFFFF"], "budget": "tiny", "parts": [
        {"name": "post", "color": 0, "ops": [{"prim": {"type": "box", "size": [0.2, 0.2, 1.0]}}]},
        {"name": "ring", "parent": "post", "color": 0,
         "ops": [{"prim": {"type": "box", "size": [0.1, 0.1, 0.1]}}] + ops_after_prim}]})


def test_offset_ring_needs_the_relaxed_form():
    prog = _ring([{"xform": {"translate": [0.5, 0, 0]}},
                  {"array": {"mode": "radial", "count": 6, "axis": "z", "angle": 360}},
                  {"xform": {"translate": [0, 0, 0.8]}}])
    assert NF.check(prog, CFG)["ring"] == "relaxed"


def test_leading_scale_folds_into_size_and_details_move_before_the_pose():
    prog = _ring([{"xform": {"scale": [2, 1, 3], "translate": [0, 0, 0.5]}},
                  {"taper": {"axis": "z", "factor": 0.5}}])
    assert NF.check(prog, CFG)["ring"] == "strict"
    ops = NF.rewrite(prog.parts[1])
    assert [o.kind for o in ops] == ["prim", "taper", "xform"] and ops[0].params["size"] == [0.2, 0.1, 0.3]


@pytest.mark.parametrize(("name", "source"), [
    (name, source) for name, source in sources(sorted(registry()), 1)
    if source[0] == "file" or source[3] == "plain"
], ids=lambda item: item if isinstance(item, str) else "")
def test_normal_form_rebuilds_seen_programs(name, source):
    prog = _load(source, CFG)
    ref = build(prog, CFG)
    chosen = NF.normal_program(prog, CFG, ref)
    rewritten = replace(prog, parts=[replace(part, ops=chosen[part.name][1]) for part in prog.parts])
    assert NF._same(ref, build(rewritten, CFG)), name


def test_part_order_is_topological_and_size_first():
    for path in sorted((ROOT / "examples").glob("[0-9a-z]*.yaml")) + sorted((ROOT / "targets/m1v2").glob("[0-4]*.yaml"))[:12]:
        prog = ir.load(path)
        order = NF.part_order(prog, CFG)
        assert sorted(order) == sorted(p.name for p in prog.parts)
        pos = {n: i for i, n in enumerate(order)}
        assert all(pos[p.parent] < pos[p.name] for p in prog.parts if p.parent), path.stem
        flipped = ir.Program(prog.object, prog.polyir_version, prog.palette, prog.budget, prog.parts[::-1])
        assert NF.part_order(flipped, CFG) == order  # independent of the file's part order
