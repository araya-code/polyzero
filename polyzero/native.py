"""The optional native (Rust, C ABI) hot paths for D52 O2, D52 9(i) and D56.

Loaded with ctypes from native/target/release (or $POLYZERO_NATIVE_LIB); std-only Rust, no Python-ABI tie, no
runtime dependency. Absent, unbuilt, stale (ABI version or source hash differ) or disabled ($POLYZERO_NATIVE=0):
`lib()` is None. The raster and hidden Judge opt-ins refuse an unavailable library. Reference builds refuse
the native kernel cache.

The native kernel step (`Arm`) is exact: the same bytes and the same errors as build._local's Python step, or a
counted fallback to that Python step (a numpy BLAS decision inside its guard band, a too-wide width the D22
bisection must handle, a state Python would crash on). Extrude's lstsq calls numpy's own LAPACK dgelsd.
"""
import ctypes
import math
import glob
import os
from collections import Counter
from pathlib import Path

import numpy as np

ABI_VERSION = 2
_LIB = None
_TRIED = False
_WHY = None
_ROOT = Path(__file__).resolve().parents[1]
_VP = ctypes.c_void_p
_I64 = ctypes.c_int64


def _path():
    env = os.environ.get("POLYZERO_NATIVE_LIB")
    if env:
        return Path(env)
    for name in ("libpz_native.so", "libpz_native.dylib", "pz_native.dll"):
        p = _ROOT / "native" / "target" / "release" / name
        if p.exists():
            return p
    return None


def source_hash(src=_ROOT / "native" / "src"):
    """FNV-1a 64 of src/*.rs as native/build.rs computes it (name + NUL + bytes + NUL, sorted by name)."""
    h = 0xcbf29ce484222325
    for p in sorted(Path(src).glob("*.rs"), key=lambda q: q.name):
        for chunk in (p.name.encode(), b"\0", p.read_bytes(), b"\0"):
            for b in chunk:
                h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def _gelsd_address():
    """Address of numpy's own LAPACK dgelsd (the OpenBLAS numpy ships), or 0."""
    for path in glob.glob(os.path.join(os.path.dirname(np.__file__), "..", "numpy.libs", "libscipy_openblas64_*")):
        try:
            return ctypes.cast(ctypes.CDLL(path).scipy_dgelsd_64_, _VP).value or 0
        except (OSError, AttributeError):
            continue
    return 0


def why_not():
    """Why lib() is None (after a call), else None."""
    return _WHY


def lib():
    """The loaded library, or None (not built, failed to load, stale, or POLYZERO_NATIVE=0)."""
    global _LIB, _TRIED, _WHY
    if os.environ.get("POLYZERO_NATIVE", "1") == "0":
        _WHY = "POLYZERO_NATIVE=0"
        return None
    if _TRIED:
        return _LIB
    _TRIED = True
    p = _path()
    if p is None:
        _WHY = "not built"
        return None
    try:
        L = ctypes.CDLL(str(p))
    except OSError as e:
        _WHY = f"load failed: {e}"
        return None
    try:
        L.pz_abi_version.restype = _I64
        L.pz_src_hash.restype = ctypes.c_uint64
        abi, built = L.pz_abi_version(), L.pz_src_hash()
    except AttributeError:
        _WHY = "stale library (no handshake)"
        return None
    if abi != ABI_VERSION:
        _WHY = f"ABI {abi} != {ABI_VERSION}"
        return None
    if built != source_hash():
        _WHY = "stale library: built from other sources (rebuild native/)"
        return None
    f32p = ctypes.POINTER(ctypes.c_float)
    i64p = ctypes.POINTER(ctypes.c_int64)
    L.pz_raster_keys.restype = _I64
    L.pz_raster_keys.argtypes = [_I64, _I64, f32p, f32p, f32p, i64p, f32p, f32p, _I64, ctypes.c_float, _I64,
                                 ctypes.c_float, i64p]
    L.pz_hidden_winding_vectors.restype = None
    L.pz_hidden_winding_vectors.argtypes = [ctypes.c_size_t, ctypes.c_size_t, _VP, _VP,
                                            ctypes.POINTER(_VP), ctypes.POINTER(_VP)]
    L.pz_hidden_distances.restype = None
    L.pz_hidden_distances.argtypes = [ctypes.c_size_t, ctypes.c_size_t, _VP, _VP, _VP, _VP]
    L.pz_set_gelsd.restype = None
    L.pz_set_gelsd.argtypes = [ctypes.c_size_t]
    L.pz_mesh_new.restype = _VP
    L.pz_mesh_new.argtypes = [_I64, _VP, _I64, _VP, _VP, _I64, _VP]
    L.pz_mesh_with_verts.restype = _VP
    L.pz_mesh_with_verts.argtypes = [_VP, _I64, _VP]
    L.pz_mesh_free.restype = None
    L.pz_mesh_free.argtypes = [_VP]
    L.pz_mesh_sizes.restype = None
    L.pz_mesh_sizes.argtypes = [_VP, _VP]
    L.pz_mesh_export.restype = None
    L.pz_mesh_export.argtypes = [_VP, _VP, _VP, _VP, _VP]
    L.pz_apply.restype = _I64
    L.pz_apply.argtypes = [_VP, _VP, _VP, _VP, _VP, _I64]
    L.pz_finalize_h.restype = _I64
    L.pz_finalize_h.argtypes = [_VP, _VP, _VP, _VP, _I64]
    L.pz_wmax.restype = _I64
    L.pz_wmax.argtypes = [_VP, _I64, _I64, _I64, _VP, ctypes.c_double, _VP, _I64, _VP]
    L.pz_set_gelsd(_gelsd_address())
    _LIB = L
    return _LIB


def provenance():
    """R11 fields for every run row that used this module."""
    import hashlib
    import subprocess
    p = _path()
    try:
        rustc = subprocess.run([os.path.expanduser("~/.cargo/bin/rustc"), "--version"], capture_output=True,
                               text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        rustc = None
    return {"native_lib_sha256": hashlib.sha256(p.read_bytes()).hexdigest() if p is not None and p.exists() else None,
            "native_src_hash": source_hash(), "native_abi": ABI_VERSION, "rustc": rustc,
            "native_loaded": lib() is not None, "native_why_not": why_not(), "gelsd": bool(_gelsd_address())}


def _ptr(a, ctype):
    return a.ctypes.data_as(ctypes.POINTER(ctype))


def raster_keys(px, py, pz, counts, zlow, zspan, res, eps, id_bits, levels_m1):
    """The packed (quantised depth, triangle id) min-key buffer of render.raster.rasterise's bucket loop, natively.
    px/py/pz: (rows, n, 3) float32; counts: (rows,) int64; zlow/zspan: (rows,) float32. -> (rows*res*res,) int64."""
    L = lib()
    if L is None:
        raise RuntimeError(f"native raster unavailable: {why_not()}")
    px, py, pz = (np.ascontiguousarray(a, dtype=np.float32) for a in (px, py, pz))
    counts = np.ascontiguousarray(counts, dtype=np.int64)
    zlow, zspan = (np.ascontiguousarray(a, dtype=np.float32).reshape(-1) for a in (zlow, zspan))
    rows, n = px.shape[0], px.shape[1]
    if px.shape != (rows, n, 3) or py.shape != px.shape or pz.shape != px.shape or counts.shape != (rows,) \
            or zlow.shape != (rows,) or zspan.shape != (rows,) or (counts > n).any() or (counts < 0).any():
        raise ValueError("raster_keys: bad shapes")
    out = np.full(rows * res * res, np.iinfo(np.int64).max, dtype=np.int64)
    L.pz_raster_keys(rows, n, _ptr(px, ctypes.c_float), _ptr(py, ctypes.c_float), _ptr(pz, ctypes.c_float),
                     _ptr(counts, ctypes.c_int64), _ptr(zlow, ctypes.c_float), _ptr(zspan, ctypes.c_float),
                     res, float(np.float32(eps)), id_bits, float(np.float32(levels_m1)), _ptr(out, ctypes.c_int64))
    return out


def _hidden_inputs(points, tri):
    L = lib()
    if L is None:
        raise RuntimeError(f"native hidden geometry unavailable: {why_not()}")
    if points.ndim != 2 or points.shape[1] != 3 or tri.ndim != 3 or tri.shape[1:] != (3, 3):
        raise ValueError("hidden geometry: expected points (m, 3) and triangles (n, 3, 3)")
    if points.dtype != np.float64 or tri.dtype != np.float64:
        raise ValueError("hidden geometry: expected float64")
    return L, np.require(points, requirements=("C", "A")), np.require(tri, requirements=("C", "A"))


def hidden_winding_vectors(points, tri):
    L, points, tri = _hidden_inputs(points, tri)
    m, n = len(points), len(tri)
    vectors = tuple(np.empty((m, n, 3)) for _ in range(4))
    lengths = tuple(np.empty((m, n)) for _ in range(3))
    if m and n:
        L.pz_hidden_winding_vectors(m, n, points.ctypes.data, tri.ctypes.data,
                                    (_VP * 4)(*(v.ctypes.data for v in vectors)),
                                    (_VP * 3)(*(v.ctypes.data for v in lengths)))
    return vectors, lengths


def hidden_distances(points, tri):
    L, points, tri = _hidden_inputs(points, tri)
    shape = (len(points), len(tri))
    distance, inside = np.empty(shape), np.empty(shape, dtype=bool)
    if distance.size:
        L.pz_hidden_distances(*shape, points.ctypes.data, tri.ctypes.data, distance.ctypes.data, inside.ctypes.data)
    return distance, inside


# ---------------------------------------------------------------- the kernel step

_KIND = {"loopcut": 1, "inset": 2, "bevel": 3, "taper": 4, "extrude": 5}
_FACES = {"all": 0, "side": 1, "top": 2, "bottom": 3, "side_+x": 4, "side_-x": 5, "side_+y": 6, "side_-y": 7}
_AXIS = {"x": 0, "y": 1, "z": 2}


class _Handle:
    """A native mesh, valid for the Python Mesh whose verts / faces / seams objects it was made for."""
    __slots__ = ("p", "verts", "faces", "seams", "L")

    def __init__(self, L, p, mesh):
        self.L, self.p = L, p
        self.verts, self.faces, self.seams = mesh.verts, mesh.faces, mesh.seams

    def valid_for(self, mesh):
        return mesh.verts is self.verts and mesh.faces is self.faces and mesh.seams is self.seams

    def __del__(self):
        if self.p:
            self.L.pz_mesh_free(self.p)
            self.p = None


def _num(x):
    return isinstance(x, (int, float, np.floating, np.integer)) and not isinstance(x, bool)


def pack(op):
    """op -> float64[8] for pz_apply, or None (not a native op, or a parameter only Python should judge)."""
    kind = _KIND.get(op.kind)
    if kind is None:
        return None
    p = op.params
    try:
        if kind in (1, 4):
            a = p["position"] if kind == 1 else p["factor"]
            if not _num(a):
                return None
            return np.array([kind, _AXIS[p["axis"]], 0, 0, a, 0, 0, 0], dtype=np.float64)
        if kind == 2:
            if not _num(p["width"]):
                return None
            return np.array([kind, 0, _FACES[p["faces"]], 0, p["width"], 0, 0, 0], dtype=np.float64)
        if kind == 3:
            sel, arg = p["edges"], 0
            if sel == "all":
                code = 0
            elif sel == "top_ring":
                code = 1
            elif sel == "bottom_ring":
                code = 2
            elif isinstance(sel, str) and sel.startswith("ring_") and sel[5:].isdigit() and str(int(sel[5:])) == sel[5:]:
                code, arg = 3, int(sel[5:])
            else:
                return None
            if not _num(p["width"]) or p["segments"] not in (1, 2) or isinstance(p["segments"], bool):
                return None
            return np.array([kind, 0, code, arg, p["width"], p["segments"], 0, 0], dtype=np.float64)
        if p["mode"] not in ("region", "individual") or not _num(p["distance"]) or not _num(p["inset"]):
            return None
        return np.array([kind, 0, _FACES[p["faces"]], 0, p["distance"], 0, p["mode"] == "region", p["inset"]],
                        dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return None


def wmax_sel(kind, selector):
    """(kind code, sel, sel_arg) of width_fit.op_wmax's (kind, selector) for pz_wmax, or None (Python only)."""
    try:
        if kind == "bevel":
            if selector in ("all", "top_ring", "bottom_ring"):
                return 1, ("all", "top_ring", "bottom_ring").index(selector), 0
            if isinstance(selector, str) and selector.startswith("ring_") and selector[5:].isdigit() \
                    and str(int(selector[5:])) == selector[5:]:
                return 1, 3, int(selector[5:])
            return None
        return 0, _FACES[selector], 0
    except (KeyError, TypeError):
        return None


class Arm:
    """build._local's per-op step natively (D52 O2). Bound to a BuildCache, never global. counts: native_ops,
    native_finalize, handles_from_python, '<step>_fallback:<why>'."""
    name = "rust"

    def __init__(self, cfg):
        L = lib()
        if L is None:
            raise RuntimeError(f"native arm unavailable: {why_not()}")
        self.L = L
        self.cfg = np.array([cfg["weld_distance_m"], cfg["planar_tol_m"], cfg["selector_normal_cos"],
                             cfg["extrude_max_residual"], cfg["extrude_max_miter"]], dtype=np.float64)
        self.msg = ctypes.create_string_buffer(512)
        self.out = _VP()
        self.counts = Counter()

    def _handle(self, mesh):
        h = getattr(mesh, "_pz", None)
        if h is not None and h.valid_for(mesh):
            return h.p
        verts = np.ascontiguousarray(mesh.verts, dtype=np.float64)
        if verts.ndim != 2 or verts.shape[1] != 3:
            return None
        faces = mesh.faces
        sizes = np.fromiter(map(len, faces), dtype=np.int64, count=len(faces))
        offs = np.zeros(len(faces) + 1, dtype=np.int64)
        np.cumsum(sizes, out=offs[1:])
        idx = np.fromiter((i for f in faces for i in f), dtype=np.int64, count=int(offs[-1]))
        seams = np.array(sorted(mesh.seams), dtype=np.int64).reshape(-1, 2)
        p = self.L.pz_mesh_new(len(verts), verts.ctypes.data, len(faces), offs.ctypes.data, idx.ctypes.data,
                               len(seams), seams.ctypes.data)
        if not p:
            return None
        self.counts["handles_from_python"] += 1
        mesh._pz = _Handle(self.L, p, mesh)
        return p

    def _export(self, p):
        from .kernel.mesh import Mesh
        sizes = np.empty(4, dtype=np.int64)
        self.L.pz_mesh_sizes(p, sizes.ctypes.data)
        nv, nf, ni, ns = (int(x) for x in sizes)
        verts = np.empty((nv, 3), dtype=np.float64)
        offs = np.empty(nf + 1, dtype=np.int64)
        idx = np.empty(ni, dtype=np.int64)
        seams = np.empty((ns, 2), dtype=np.int64)
        self.L.pz_mesh_export(p, verts.ctypes.data, offs.ctypes.data, idx.ctypes.data, seams.ctypes.data)
        out = Mesh.__new__(Mesh)
        out.verts = verts
        flat = idx.tolist()
        if nf and ni == 3 * nf:
            it = iter(flat)
            out.faces = list(zip(it, it, it))
        else:
            o = offs.tolist()
            out.faces = [tuple(flat[o[j]:o[j + 1]]) for j in range(nf)]
        out.seams = set(map(tuple, seams.tolist()))
        out._pz = _Handle(self.L, p, out)
        return out

    def _result(self, status, step):
        from .kernel.mesh import KernelError
        if status in (0, 3):
            return self._export(self.out.value)
        if status == 1:
            code, _, detail = self.msg.value.decode().partition("\t")
            raise KernelError(code, detail)
        self.counts[f"{step}_fallback:{self.msg.value.decode() if status == 2 else 'bad input'}"] += 1
        return None

    def apply(self, mesh, op):
        """build.apply + Mesh.finalize + the coincident check: (Mesh, was an empty-selection no-op); raises
        KernelError like the Python step; None = not native or a fallback (the caller runs the Python step)."""
        packed = pack(op)
        if packed is None or mesh is None:
            return None
        p = self._handle(mesh)
        if p is None:
            self.counts["apply_fallback:handle"] += 1
            return None
        status = self.L.pz_apply(p, packed.ctypes.data, self.cfg.ctypes.data, ctypes.byref(self.out), self.msg, 512)
        if status == 1:
            self.counts["native_ops"] += 1
            code, _, detail = self.msg.value.decode().partition("\t")
            if code == "no_cut":  # ops.loopcut's detail, formatted by Python as Python does
                detail = f"{op.params['axis']} {op.params['position']}"
            from .kernel.mesh import KernelError
            raise KernelError(code, detail)
        out = self._result(status, "apply")
        if out is None:
            return None
        self.counts["native_ops"] += 1
        return out, status == 3

    def wmax(self, mesh, kind, selector, w_top=None, samples=()):
        """width_fit.op_wmax(mesh, kind, selector, cfg, w_top, samples)[0] natively; returns (handled, w or None):
        handled False = not native (the caller runs op_wmax)."""
        code = wmax_sel(kind, selector)
        if code is None or mesh is None:
            return False, None
        p = self._handle(mesh)
        if p is None:
            self.counts["wmax_fallback:handle"] += 1
            return False, None
        s = np.ascontiguousarray(samples, dtype=np.float64).reshape(-1)
        w = ctypes.c_double()
        top = math.nan if w_top is None else float(w_top)
        status = self.L.pz_wmax(p, code[0], code[1], code[2], self.cfg.ctypes.data, top, s.ctypes.data, len(s),
                                ctypes.byref(w))
        if status not in (0, 4):
            self.counts["wmax_fallback:bad input"] += 1
            return False, None
        self.counts["native_wmax"] += 1
        return True, (w.value if status == 0 else None)

    def finalize(self, mesh, source=None):
        """Mesh.finalize + the coincident check (KernelError like the Python pair), or None (fallback). `source`: the
        op's input mesh; when `mesh` has its faces and seams (an xform), its handle's topology is reused."""
        p = None
        h = getattr(source, "_pz", None)
        if h is not None and h.valid_for(source) and len(mesh.verts) == len(source.verts) \
                and mesh.faces == source.faces and mesh.seams == source.seams:
            verts = np.ascontiguousarray(mesh.verts, dtype=np.float64)
            p = self.L.pz_mesh_with_verts(h.p, len(verts), verts.ctypes.data)
            if p:
                mesh._pz = _Handle(self.L, p, mesh)
        if not p:
            p = self._handle(mesh)
        if p is None:
            self.counts["finalize_fallback:handle"] += 1
            return None
        status = self.L.pz_finalize_h(p, self.cfg.ctypes.data, ctypes.byref(self.out), self.msg, 512)
        out = self._result(status, "finalize")
        if out is not None:
            self.counts["native_finalize"] += 1
        return out
