"""D50 leaf round: BuildCache(prefix=True) resumes a part from its longest cached op prefix. Equivalence with the
old path (BuildCache(prefix=False)): per part the same pre-pose digest, frame and placement bytes, the same
kernel/IR errors, on every op prefix of the 7 and the generator samples, walked in step-8 order (each program =
the previous + one op), plus sibling variants of the last op (shared prefix, different last op)."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from helpers import CFG
from polyzero import ir
from polyzero.ir.schema import IRError, Op
from polyzero.kernel import build
from polyzero.kernel.build import BuildCache
from polyzero.kernel.mesh import KernelError

ROOT = Path(__file__).resolve().parents[1]
PROGRAMS = sorted((ROOT / "examples").glob("*.yaml")) + sorted((ROOT / "docs/m2/gen_pilot/samples").glob("*.yaml"))[:12]


def outcome(program, cache):
    try:
        parts = build(program, CFG, cache)
    except (KernelError, IRError) as e:
        return ("error", type(e).__name__, getattr(e, "code", str(e)), getattr(e, "part", None), getattr(e, "op_index", None))
    return [(p.name, p.key, p.mesh.verts.tobytes(), tuple(p.mesh.faces), p.frame.tobytes(),
             None if p.place is None else p.place.tobytes()) for p in parts]


def walk(program):
    """Programs in step-8 order: parts in order, each part's ops one at a time (earlier parts complete)."""
    for n, part in enumerate(program.parts):
        names = {p.name for p in program.parts[:n + 1]}
        if part.parent and part.parent not in names:
            continue
        for i in range(1, len(part.ops) + 1):
            cut = replace(part, ops=list(part.ops[:i]))
            yield replace(program, parts=list(program.parts[:n]) + [cut])
            last = part.ops[i - 1]
            for scale in (1.03, 0.97):  # siblings: same prefix, a different last op
                params = {k: ([v * scale for v in val] if k in ("size", "offset", "translate") and isinstance(val, list)
                              else val * scale if k in ("width", "distance", "factor", "position") and isinstance(val, float)
                              else val) for k, val in last.params.items()}
                sib = replace(part, ops=list(part.ops[:i - 1]) + [Op(last.kind, params)])
                yield replace(program, parts=list(program.parts[:n]) + [sib])


@pytest.mark.parametrize("path", PROGRAMS, ids=lambda p: p.stem)
def test_prefix_cache_is_byte_identical_to_the_old_cache(path):
    program = ir.load(path)
    new, old_states = BuildCache(CFG, prefix=True), []
    compared = 0
    for prog in walk(program):
        got = outcome(prog, new)
        want = outcome(prog, BuildCache(CFG))  # fresh old-path cache: no state shared with the new one
        assert got == want, (path.stem, compared)
        compared += 1
    assert compared > 0 and new.prefix.reused > 0  # the walk really resumed from cached prefixes


def test_prefix_cache_is_capped():
    cfg = dict(CFG, build_prefix_limit=5)
    cache = BuildCache(cfg, prefix=True)
    for prog in walk(ir.load(ROOT / "examples" / "watchtower.yaml")):
        outcome(prog, cache)
    assert len(cache.prefix.items) <= 5


def test_prefix_cache_is_off_by_default():
    assert BuildCache(CFG).prefix is None


def reference(program, native=None, prefix=None):
    """outcome() of an uncached build, with the mesh seams (transforms applied in op order)."""
    try:
        parts = build(program, CFG, native=native, prefix=prefix)
    except (KernelError, IRError) as e:
        return ("error", type(e).__name__, getattr(e, "code", str(e)), getattr(e, "part", None), getattr(e, "op_index", None))
    return [(p.name, p.parent, p.mesh.verts.tobytes(), tuple(p.mesh.faces), sorted(p.mesh.seams), p.frame.tobytes())
            for p in parts]


@pytest.mark.parametrize("native", [False, "scalar"])
@pytest.mark.parametrize("path", PROGRAMS, ids=lambda p: p.stem)
def test_reference_order_build_resumes_from_the_prefix_cache(path, native):
    """build(..., prefix=) = the plain build byte for byte (BuildCache's factored poses are not: float noise)."""
    program = ir.load(path)
    bc = BuildCache(CFG, prefix=True, native=native)
    for n, prog in enumerate(walk(program)):
        want = reference(prog)
        assert reference(prog, bc.native, bc.prefix) == want, (path.stem, n)
        assert reference(prog, bc.native, bc.prefix) == want, (path.stem, n, "replay")  # the cache was not moved
    assert bc.prefix.reused > 0


def test_prefix_build_refuses_a_build_cache():
    bc = BuildCache(CFG, prefix=True)
    with pytest.raises(ValueError, match="prefix"):
        build(ir.load(PROGRAMS[0]), CFG, bc, prefix=bc.prefix)
