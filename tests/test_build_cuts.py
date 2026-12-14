"""D52 O2 run 2 shared cuts (o2_log section 4): K2's analyse fast path never accepts what the full analyse rejects
and gives the same normal form; K1/K3/K4's cached build equals the pre-cut cached branch byte for byte and shares
read-only arrays only. scripts/o2_cuts_check.py runs the same comparison over every harness child and the 45."""
import copy
import dataclasses
import importlib
from pathlib import Path

import numpy as np
import pytest

from helpers import CFG
from polyzero import ir
from polyzero.ir.schema import to_dict
from polyzero.ir.validator import analyse
from polyzero.kernel import build
from polyzero.kernel.build import BuildCache

B = importlib.import_module("polyzero.kernel.build")
EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.yaml"))


def example(name):
    return ir.load(EXAMPLES[[p.stem for p in EXAMPLES].index(name)])


def well():
    return example("well")


def table():  # parents + mirrored parts
    return example("table")


def with_part(prog, i, **change):
    parts = list(prog.parts)
    parts[i] = dataclasses.replace(parts[i], **change)
    return dataclasses.replace(prog, parts=parts)


def with_op(prog, i, j, params):
    ops = list(prog.parts[i].ops)
    ops[j] = dataclasses.replace(ops[j], params=params)
    return with_part(prog, i, ops=ops)


def variants(prog):
    """Programs one field away from a valid one: each must get the full analyse's errors, never the fast path."""
    p0 = prog.parts[0]
    root = next(i for i, p in enumerate(prog.parts) if p.parent is None)
    child = next(i for i, p in enumerate(prog.parts) if p.parent is not None)
    first = dict(prog.parts[0].ops[0].params)
    yield "colour out of range", with_part(prog, 0, color=len(prog.palette))
    yield "colour bool", with_part(prog, 0, color=True)
    yield "colour float", with_part(prog, 0, color=float(p0.color))
    yield "colour numpy", with_part(prog, 0, color=np.int64(p0.color))
    yield "material", with_part(prog, 0, material="wood")
    yield "material numpy str", with_part(prog, 0, material=np.str_(""))
    yield "material bytes", with_part(prog, 0, material=b"")
    yield "slot", with_part(prog, 0, material_slot=1)
    yield "mirror", with_part(prog, 0, mirror="z")
    yield "bad name", with_part(prog, 0, name="Bad Name")
    yield "duplicate name", with_part(prog, 1, name=prog.parts[0].name)
    yield "missing parent", with_part(prog, child, parent="nobody")
    yield "cycle", with_part(prog, root, parent=prog.parts[child].name)
    yield "no prim first", with_part(prog, 0, ops=list(p0.ops[1:]) + [p0.ops[0]])
    yield "two prims", with_part(prog, 0, ops=list(p0.ops) + [p0.ops[0]])
    yield "too many ops", with_part(prog, 0, ops=[p0.ops[0]] + [p0.ops[-1]] * 40)
    yield "budget", dataclasses.replace(prog, budget="huge")
    yield "palette hex", dataclasses.replace(prog, palette=["#12345"] + list(prog.palette[1:]))
    yield "palette tuple", dataclasses.replace(prog, palette=tuple(prog.palette))
    yield "version bool", dataclasses.replace(prog, polyir_version=True)
    yield "version float", dataclasses.replace(prog, polyir_version=float(prog.polyir_version))
    yield "object name", dataclasses.replace(prog, object="Not Snake")
    yield "numpy param", with_op(prog, 0, 0, {k: (np.float64(v) if type(v) is float else v) for k, v in first.items()})
    yield "bool param", with_op(prog, 0, 0, {k: (True if type(v) is int else v) for k, v in first.items()})
    yield "param out of range", with_op(prog, 0, 0, {k: (-5.0 if type(v) is float else v) for k, v in first.items()})


def same_analysis(a, b):
    assert a[0] == b[0]
    assert (a[1] is None) == (b[1] is None)
    if a[1] is not None:
        assert to_dict(a[1]) == to_dict(b[1])


CASES = [(n, "table", p) for n, p in variants(table())] + [
    ("tiny budget: copies over the cap", "well", dataclasses.replace(well(), budget="tiny"))]


@pytest.mark.parametrize("name,base,prog", CASES, ids=[c[0] for c in CASES])
def test_fast_path_never_accepts_an_invalid_variant(name, base, prog):
    memo = {}
    base = example(base)
    assert analyse(base, CFG, memo)[0] == []
    assert analyse(base, CFG, memo)[0] == []  # primed: header, structure, every part's ops
    same_analysis(analyse(prog, CFG), analyse(prog, CFG, memo))
    same_analysis(analyse(prog, CFG), analyse(prog, CFG, memo))  # and again, after the variant's own entries


def test_fast_path_gives_the_full_normal_form():
    memo = {}
    for path in EXAMPLES:
        prog = ir.load(path)
        for _ in range(3):
            same_analysis(analyse(prog, CFG), analyse(prog, CFG, memo))


def test_memo_is_bound_to_one_cfg():
    memo = {}
    analyse(well(), CFG, memo)
    other = copy.deepcopy(CFG)
    analyse(well(), other, memo)
    assert memo["cfg"] is other and all(memo.get(k) is not None for k in memo)


def outcome(parts):
    return [(p.name, p.parent, p.color, p.mesh.verts.tobytes(), tuple(p.mesh.faces), frozenset(p.mesh.seams),
             p.frame.tobytes(), p.key, p.place.tobytes()) for p in parts]


@pytest.mark.parametrize("native", [False, "scalar"])
def test_cached_build_equals_the_pre_cut_branch(native):
    new, old = BuildCache(CFG, prefix=True, native=native), BuildCache(CFG, prefix=True, native=native)
    del old.layout  # build() then takes the pre-cut cached branch and _part_key the tuple key
    for _ in range(2):  # second pass: every K1 / K3 / K4 memo hits
        for path in EXAMPLES:
            prog = ir.load(path)
            assert outcome(build(prog, CFG, old)) == outcome(build(prog, CFG, new))


def test_shared_arrays_are_read_only_and_uncached_stays_writable():
    cache = BuildCache(CFG, prefix=True)
    a, b = build(well(), CFG, cache), build(well(), CFG, cache)
    for x, y in zip(a, b):
        assert x.mesh.verts is y.mesh.verts  # K1: unchanged parts share their placed mesh
        for arr in (x.mesh.verts, x.frame, x.place):
            assert not arr.flags.writeable
    for p in build(well(), CFG):
        assert p.mesh.verts.flags.writeable and p.frame.flags.writeable
