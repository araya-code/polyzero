"""D52 O2: the native (Rust) arm and its pure-Python scalar control arm give the Python kernel's bytes; the path is
bound to a BuildCache and refused by reference builds; analyse's search memo gives the same normal form.

Runs under POLYZERO_NATIVE=0 too: the Rust tests skip (the library is refused), the control arm still runs."""
import importlib
import math
from pathlib import Path

import numpy as np
import pytest

from helpers import CFG, part, prim, program
from polyzero import ir, native
from polyzero.ir.validator import _plain, analyse
from polyzero.kernel import KernelError, build, scalar_arm
from polyzero.kernel.build import BuildCache, require_python
from polyzero.kernel.width_fit import op_wmax
from polyzero.model import width_mask as WM

B = importlib.import_module("polyzero.kernel.build")
EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.yaml"))
HAVE_RUST = native.lib() is not None
rust = pytest.mark.skipif(not HAVE_RUST, reason=f"native library refused: {native.why_not()}")


def arms():
    out = [scalar_arm.Arm(CFG)]
    if HAVE_RUST:
        out.append(native.Arm(CFG))
    return out


def same_bytes(a, b):
    assert [p.name for p in a] == [p.name for p in b]
    for x, y in zip(a, b):
        assert x.mesh.verts.tobytes() == y.mesh.verts.tobytes(), x.name
        assert list(x.mesh.faces) == list(y.mesh.faces), x.name
        assert x.mesh.seams == y.mesh.seams, x.name
        assert x.frame.tobytes() == y.frame.tobytes(), x.name


@rust
def test_handshake_matches_the_sources():
    L = native.lib()
    assert L.pz_abi_version() == native.ABI_VERSION
    assert L.pz_src_hash() == native.source_hash()
    prov = native.provenance()
    assert prov["native_abi"] == native.ABI_VERSION and len(prov["native_lib_sha256"]) == 64 and prov["native_loaded"]


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_examples_byte_identical_on_every_arm(path):
    prog = ir.load(path)
    ref = build(prog, CFG)
    for arm in arms():
        same_bytes(ref, build(prog, CFG, native=arm))
        assert not [k for k in arm.counts if "fallback" in k], (arm.name, dict(arm.counts))
        assert arm.counts["native_ops"] + arm.counts["native_finalize"] > 0


@pytest.mark.parametrize("path", EXAMPLES[:3], ids=lambda p: p.stem)
def test_native_cache_equals_the_python_cache(path):
    prog = ir.load(path)
    for arm in arms():
        a, b = BuildCache(CFG, prefix=True), BuildCache(CFG, prefix=True)
        b.native = arm
        for _ in range(2):  # second pass: part-cache and memo hits
            same_bytes(build(prog, CFG, a), build(prog, CFG, b))


def test_too_wide_falls_back_to_the_python_clamp():
    """A width past w_max: the D22 bisection stays Python (counted fallback), the result is the Python one."""
    prog = program(part("a", [prim(), {"inset": {"faces": "top", "width": 0.6}}]))
    ref = build(prog, CFG)
    for arm in arms():
        same_bytes(ref, build(prog, CFG, native=arm))
        assert arm.counts["apply_fallback:too wide"] == 1


def test_kernel_errors_match():
    prog = program(part("a", [prim(), {"extrude": {"faces": "top", "distance": -2.0, "mode": "individual"}}]))
    with pytest.raises(KernelError) as want:
        build(prog, CFG)
    for arm in arms():
        with pytest.raises(KernelError) as got:
            build(prog, CFG, native=arm)
        assert (got.value.code, got.value.detail, got.value.op_index) == \
            (want.value.code, want.value.detail, want.value.op_index)


def _contexts():
    """(mesh, kind, selector) at every op prefix of every example part, for inset / bevel selectors."""
    out = []
    for path in EXAMPLES:
        _, prog = analyse(ir.load(path), CFG)
        for p in prog.parts:
            for k in range(1, len(p.ops) + 1):
                try:
                    mesh, _ = B._local(p, CFG, ops=p.ops[:k])
                except KernelError:
                    break
                for sel in ("all", "top", "side", "bottom", "side_+x"):
                    out.append((mesh, "inset", sel))
                for sel in ("all", "top_ring", "bottom_ring", "ring_1", "ring_2"):
                    out.append((mesh, "bevel", sel))
    return out


@pytest.mark.parametrize("d", [0.3, 1.0, 3.0])
def test_wmax_identical_on_every_arm(d):
    top, samples = WM.top_width(d), WM.edges(d)
    ctx = _contexts()
    assert len(ctx) > 200
    for arm in arms():
        for mesh, kind, sel in ctx:
            want, _ = op_wmax(mesh, kind, sel, CFG, top, samples)
            handled, got = arm.wmax(mesh, kind, sel, top, samples)
            assert handled
            assert got == want or (got is not None and want is not None and math.isnan(got) and math.isnan(want)), \
                (arm.name, kind, sel, want, got)


def test_reference_builds_refuse_a_native_arm():
    arm = scalar_arm.Arm(CFG)
    cache = BuildCache(CFG)
    cache.native = arm
    with pytest.raises(RuntimeError):
        require_python(cache)
    with pytest.raises(RuntimeError):
        require_python(native=arm)
    require_python(BuildCache(CFG))
    with pytest.raises(ValueError):
        build(ir.load(EXAMPLES[0]), CFG, cache, native=arm)
    prog = ir.load(EXAMPLES[0])
    old = B._REFERENCE[0]
    B._REFERENCE[0] = True
    try:
        with pytest.raises(RuntimeError):
            build(prog, CFG, native=arm)
        with pytest.raises(RuntimeError):
            build(prog, CFG, cache)
        build(prog, CFG, BuildCache(CFG))  # the Python cache still builds
    finally:
        B._REFERENCE[0] = old


def test_nf_trace_refuses_a_native_arm():
    from polyzero.kernel.width_nf import Trace
    old = B._observer
    B._observer = Trace()
    try:
        with pytest.raises(RuntimeError):
            build(ir.load(EXAMPLES[0]), CFG, native=scalar_arm.Arm(CFG))
    finally:
        B._observer = old


def test_analyse_memo_gives_the_same_normal_form():
    memo = {}
    for path in EXAMPLES:
        prog = ir.load(path)
        want = analyse(prog, CFG)
        for _ in range(2):
            got = analyse(prog, CFG, memo)
            assert got[0] == want[0]
            assert repr(ir.to_dict(got[1])) == repr(ir.to_dict(want[1]))
    assert memo


def test_plain_keys_are_exact():
    assert _plain({"a": [1, 2.0, True, None, "x"]})
    assert not _plain({"a": np.float64(1.0)}) and not _plain({1: 2}) and not _plain({"a": object()})
    assert repr([("t", {"w": -0.0})]) != repr([("t", {"w": 0.0})])
    assert repr([("t", {"w": 1})]) != repr([("t", {"w": 1.0})]) != repr([("t", {"w": True})])


# ---- control arm as the STOP C search kernel (advisor 15 Dec, Q3 (ii)-(iv))

def test_cache_binds_the_control_arm_through_the_constructor():
    cache = BuildCache(CFG, prefix=True, native="scalar")
    assert cache.native.name == "scalar"
    assert BuildCache(CFG, prefix=True).native is None and BuildCache(CFG, native="off").native is None
    with pytest.raises(ValueError):
        BuildCache(CFG, native="numpy")
    ref = BuildCache(CFG, prefix=True)
    for path in EXAMPLES:
        prog = ir.load(path)
        same_bytes(build(prog, CFG, ref), build(prog, CFG, cache))
    assert cache.native.counts["native_ops"] > 0


def test_control_arm_refuses_a_changed_kernel(monkeypatch):
    assert scalar_arm.mirror_hash() == scalar_arm.MIRROR_SHA  # the committed kernel is the verified one
    monkeypatch.setattr(scalar_arm, "MIRROR_SHA", "0" * 64)
    with pytest.raises(RuntimeError, match="mirrors changed"):
        scalar_arm.Arm(CFG)


def test_mirror_hash_reads_the_sources_not_wrapped_objects(monkeypatch):
    monkeypatch.setattr(scalar_arm, "_MIRROR_GOT", [])
    monkeypatch.setattr(B, "_clamped", lambda *a: None)  # a harness wrapper (leaf_sibling_build counts clamps)
    assert scalar_arm.mirror_hash() == scalar_arm.MIRROR_SHA


def test_control_arm_without_lapack_falls_back_byte_identical(monkeypatch):
    """No numpy dgelsd found (e.g. a non-Linux numpy wheel): extrude takes the numpy step, counted, same bytes."""
    monkeypatch.setattr(native, "_gelsd_address", lambda: 0)
    monkeypatch.setattr(scalar_arm, "_GELSD", None)
    ref, cache = BuildCache(CFG, prefix=True), BuildCache(CFG, prefix=True, native="scalar")
    for path in EXAMPLES:
        prog = ir.load(path)
        same_bytes(build(prog, CFG, ref), build(prog, CFG, cache))
        same_bytes(build(prog, CFG), build(prog, CFG, native=scalar_arm.Arm(CFG)))  # uncached: same
    assert cache.native.counts["apply_fallback:no lapack"] > 0
    assert scalar_arm.provenance()["gelsd"] is False


def test_control_arm_provenance():
    p = scalar_arm.provenance()
    assert p["scalar_mirror_ok"] is True and len(p["scalar_arm_sha256"]) == 64
    assert p["numpy"] == np.__version__
