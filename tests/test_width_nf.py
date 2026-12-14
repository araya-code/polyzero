"""D52 O1 width normal form (kernel.width_nf): data = what is built (D53 R13); advisor review change 1.

Cases (b)-(d) never occur in the generator pilot / the 45 / the 7 (docs/m2/o1/o1_measure.md), so they are tested
here on synthetic programs (R9). Case (a) stores round(use, canonical_decimals) (the IR precision; D52 amendment).
"""
import importlib
from pathlib import Path

import numpy as np
import pytest

from helpers import CFG, part, prim, program, xform
from polyzero import ir
from polyzero.ir.schema import to_dict
from polyzero.judge.checks import check
from polyzero.kernel import build
from polyzero.kernel import width_nf
from polyzero.kernel.build import BuildCache
from polyzero.kernel.width_nf import NFError, is_normal, normalise, trace

ROOT = Path(__file__).resolve().parents[1]
B = importlib.import_module("polyzero.kernel.build")
THIN = prim(size=[0.02, 0.02, 1.0])  # every inset / bevel wider than ~1 cm fails; 0.45x is under the 5 mm floor


def outcome(prog):
    return [(p.name, p.mesh.verts.tobytes(), tuple(p.mesh.faces), p.frame.tobytes()) for p in build(prog, CFG)]


def gates(prog):
    return sorted(repr(f) for f in check(build(prog, CFG), prog, CFG))


def assert_nf(prog, cases, exact):
    nf, t, counts = normalise(prog, CFG)
    dv = counts.pop("max_dv")
    assert counts == cases
    assert dv == 0.0 if exact else 0.0 < dv <= width_nf.MAX_DV
    assert is_normal(nf, CFG)                                    # NF makes no D22 repair: zero clamps, zero no-ops
    nf2, _, counts2 = normalise(nf, CFG)
    assert counts2 == {} and to_dict(nf2) == to_dict(nf)         # idempotent
    a, b = outcome(prog), outcome(nf)
    assert [(x[0], x[2]) for x in a] == [(y[0], y[2]) for y in b]  # same parts and faces
    if exact:
        assert a == b                                            # byte-identical verts, faces, frames
    else:
        dv = max(np.abs(np.frombuffer(x[1]) - np.frombuffer(y[1])).max() for x, y in zip(a, b))
        assert dv <= 1e-4
    assert gates(prog) == gates(nf)                              # gates re-run on the NF program, not inherited
    return nf


def ops_of(nf, name="a"):
    return [(op.kind, dict(op.params)) for op in next(p for p in nf.parts if p.name == name).ops]


def test_observer_is_off_by_default_and_restored():
    assert B._observer is None
    trace(program(part(ops=[prim(), {"inset": {"faces": "top", "width": 0.6}}])), CFG)
    assert B._observer is None
    t = trace(program(part(ops=[prim(), {"loopcut": {"axis": "z", "position": 2.0}}])), CFG)  # fails to build
    assert t.error and B._observer is None


def test_a_inset_clamped_width_becomes_the_used_width_at_ir_precision():
    prog = program(part(ops=[prim(), {"inset": {"faces": "top", "width": 0.6}}]))
    t = trace(prog, CFG)
    (e,) = t.events
    nf = assert_nf(prog, {"a_inset_width_use": 1}, exact=False)
    assert ops_of(nf)[1][1]["width"] == round(e.use, CFG["canonical_decimals"]) < 0.6


def test_a_bevel_clamped():
    nf = assert_nf(program(part(ops=[prim(), {"bevel": {"edges": "all", "width": 0.6}}])), {"a_bevel_width_use": 1},
                   exact=False)
    assert ops_of(nf)[1][1]["width"] < 0.6


def test_a_extrude_inset_clamped():
    nf = assert_nf(program(part(ops=[prim(), {"extrude": {"faces": "top", "distance": 0.2, "inset": 0.9}}])),
                   {"a_extrude_inset_use": 1}, exact=False)
    assert 0 < ops_of(nf)[1][1]["inset"] < 0.9


@pytest.mark.parametrize("op,case", [
    ({"inset": {"faces": "top", "width": 0.5}}, "b_inset_drop"),
    ({"bevel": {"edges": "all", "width": 0.5}}, "b_bevel_drop"),
    ({"bevel": {"edges": "top_ring", "width": 0.5}}, "b_bevel_drop"),
])
def test_b_clamp_to_nothing_drops_the_op(op, case):
    prog = program(part(ops=[THIN, op, {"taper": {"axis": "z", "factor": 0.5}}]))
    nf = assert_nf(prog, {case: 1}, exact=True)
    assert [k for k, _ in ops_of(nf)] == ["prim", "taper"]


def test_c_extrude_whose_inset_clamps_to_nothing_keeps_the_extrude_with_inset_zero():
    prog = program(part(ops=[THIN, {"extrude": {"faces": "top", "distance": 0.1, "inset": 0.5}}]))
    nf = assert_nf(prog, {"c_extrude_inset_zero": 1}, exact=True)
    kind, params = ops_of(nf)[1]
    assert kind == "extrude" and params["inset"] == 0.0 and params["distance"] == 0.1


@pytest.mark.parametrize("op", [
    {"bevel": {"edges": "ring_5", "width": 0.1}},
    {"extrude": {"faces": "top", "distance": 0.1}},
    {"inset": {"faces": "top", "width": 0.1}},
], ids=["bevel_ring_out_of_range", "extrude_cone_top", "inset_cone_top"])
def test_d_empty_selection_drops_the_op(op):
    prog = program(part(ops=[prim("cone"), op]))
    nf = assert_nf(prog, {"d_empty_drop": 1}, exact=True)
    assert [k for k, _ in ops_of(nf)] == ["prim"]


def test_every_case_in_one_program_with_parents_mirrors_and_a_pose():
    prog = program(
        part("base", [prim(), {"inset": {"faces": "top", "width": 0.6}}, {"bevel": {"edges": "ring_5", "width": 0.1}},
                      xform(translate=(0, 0, 0.5))]),
        part("arm", [THIN, {"bevel": {"edges": "all", "width": 0.5}},
                     {"extrude": {"faces": "top", "distance": 0.1, "inset": 0.5}}, xform(translate=(0.8, 0, 0))],
             parent="base", mirror="x"),
        part("cap", [prim(), {"extrude": {"faces": "top", "distance": 0.2, "inset": 0.9}}, xform(translate=(0, 0, 1.5))],
             parent="base"))
    nf = assert_nf(prog, {"a_inset_width_use": 1, "d_empty_drop": 1, "b_bevel_drop": 1, "c_extrude_inset_zero": 1,
                          "a_extrude_inset_use": 1}, exact=False)
    assert [k for k, _ in ops_of(nf, "base")] == ["prim", "inset", "xform"]
    assert [k for k, _ in ops_of(nf, "arm")] == ["prim", "extrude", "xform"]


def test_input_program_is_not_changed():
    prog = program(part(ops=[THIN, {"inset": {"faces": "top", "width": 0.5}}]))
    before = to_dict(prog)
    normalise(prog, CFG)
    assert to_dict(prog) == before


def test_a_program_that_does_not_build_has_no_nf():
    with pytest.raises(NFError):
        normalise(program(part(ops=[prim(), {"loopcut": {"axis": "z", "position": 2.0}}])), CFG)


def test_trace_refuses_a_cached_build():
    prog = program(part(ops=[prim(), {"inset": {"faces": "top", "width": 0.6}}]))
    B._observer = width_nf.Trace()
    try:
        with pytest.raises(RuntimeError):
            build(prog, CFG, BuildCache(CFG, prefix=True))
    finally:
        B._observer = None


def test_nf_that_still_needs_a_repair_is_refused(monkeypatch):
    monkeypatch.setattr(width_nf, "is_normal", lambda prog, cfg: False)
    with pytest.raises(NFError) as e:
        normalise(program(part(ops=[prim(), {"inset": {"faces": "top", "width": 0.6}}])), CFG)
    assert e.value.code == "nf_not_normal"


def test_nf_vertex_shift_above_the_limit_stops(monkeypatch):
    monkeypatch.setattr(width_nf, "MAX_DV", 0.0)
    with pytest.raises(NFError) as e:
        normalise(program(part(ops=[prim(), {"bevel": {"edges": "all", "width": 0.6}}])), CFG)
    assert e.value.code == "nf_dv_too_large"


def test_a_program_without_repairs_is_returned_unchanged():
    prog = program(part(ops=[prim(), {"inset": {"faces": "top", "width": 0.1}}]))
    nf, t, counts = normalise(prog, CFG)
    assert counts == {} and not t.events and to_dict(nf) == to_dict(prog)


def test_the_45_and_the_7():
    """Corpus evidence (o1_measure.md): 2 of the 45 clamp (one bevel, one extrude inset), the 7 never do."""
    paths = sorted((ROOT / "targets/m1v2").glob("[0-9]*.yaml")) + sorted((ROOT / "examples").glob("*.yaml"))
    changed = 0
    for path in paths:
        prog = ir.load(path)
        t = trace(prog, CFG)
        assert t.error is None
        if t.events:
            changed += 1
            assert {e.what for e in t.events} == {"clamp"}
            assert_nf(prog, {"a_bevel_width_use": 1} if t.events[0].kind == "bevel" else {"a_extrude_inset_use": 1},
                      exact=False)
    assert changed == 2
