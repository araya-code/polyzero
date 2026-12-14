"""D52 O2 prototype: the optional native (Rust, C ABI) hot path for SEARCH ONLY (D52 9(i)).

Loaded with ctypes from native/target/release (or $POLYZERO_NATIVE_LIB); std-only Rust, no Python-ABI tie, no
runtime dependency. Absent, unbuilt or disabled ($POLYZERO_NATIVE=0): `lib()` is None and every caller keeps its
Python path, which stays the reference (the judge, dataset records and final outputs never use this module).
"""
import ctypes
import os
from pathlib import Path

import numpy as np

_LIB = None
_TRIED = False
_ROOT = Path(__file__).resolve().parents[1]


def _path():
    env = os.environ.get("POLYZERO_NATIVE_LIB")
    if env:
        return Path(env)
    for name in ("libpz_native.so", "libpz_native.dylib", "pz_native.dll"):
        p = _ROOT / "native" / "target" / "release" / name
        if p.exists():
            return p
    return None


def lib():
    """The loaded library, or None (not built, failed to load, or POLYZERO_NATIVE=0)."""
    global _LIB, _TRIED
    if os.environ.get("POLYZERO_NATIVE", "1") == "0":
        return None
    if not _TRIED:
        _TRIED = True
        p = _path()
        if p is not None:
            try:
                L = ctypes.CDLL(str(p))
            except OSError:
                L = None
            if L is not None:
                f32p, i64p = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int64)
                L.pz_raster_keys.restype = ctypes.c_int64
                L.pz_raster_keys.argtypes = [ctypes.c_int64, ctypes.c_int64, f32p, f32p, f32p, i64p, f32p, f32p,
                                             ctypes.c_int64, ctypes.c_float, ctypes.c_int64, ctypes.c_float, i64p]
                L.pz_finalize.restype = ctypes.c_int64
                L.pz_finalize.argtypes = ([ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, i64p, i64p,
                                           ctypes.c_int64, i64p, ctypes.c_double, ctypes.c_double, ctypes.c_int64,
                                           ctypes.c_int64] + [i64p] * 5)
                _LIB = L
    return _LIB


def _ptr(a, ctype):
    return a.ctypes.data_as(ctypes.POINTER(ctype))


def raster_keys(px, py, pz, counts, zlow, zspan, res, eps, id_bits, levels_m1):
    """The packed (quantised depth, triangle id) min-key buffer of render.raster.rasterise's bucket loop, natively.
    px/py/pz: (rows, n, 3) float32; counts: (rows,) int64; zlow/zspan: (rows,) float32. -> (rows*res*res,) int64."""
    L = lib()
    px, py, pz = (np.ascontiguousarray(a, dtype=np.float32) for a in (px, py, pz))
    counts = np.ascontiguousarray(counts, dtype=np.int64)
    zlow, zspan = (np.ascontiguousarray(a, dtype=np.float32).reshape(-1) for a in (zlow, zspan))
    rows, n = px.shape[0], px.shape[1]
    out = np.full(rows * res * res, np.iinfo(np.int64).max, dtype=np.int64)
    L.pz_raster_keys(rows, n, _ptr(px, ctypes.c_float), _ptr(py, ctypes.c_float), _ptr(pz, ctypes.c_float),
                     _ptr(counts, ctypes.c_int64), _ptr(zlow, ctypes.c_float), _ptr(zspan, ctypes.c_float),
                     res, float(np.float32(eps)), id_bits, float(np.float32(levels_m1)), _ptr(out, ctypes.c_int64))
    return out


def finalize_check(mesh, cfg):
    """Mesh.finalize(planar_tol_m) then the coincident-faces check, natively: the new Mesh, or KernelError
    ("degenerate" / "concave_face" / "coincident_faces") like build._local's Python pair."""
    from .kernel.mesh import KernelError, Mesh
    L = lib()
    faces = mesh.faces
    sizes = np.fromiter((len(f) for f in faces), dtype=np.int64, count=len(faces))
    offs = np.zeros(len(faces) + 1, dtype=np.int64)
    np.cumsum(sizes, out=offs[1:])
    idx = np.fromiter((i for f in faces for i in f), dtype=np.int64, count=int(offs[-1]))
    seams = np.array(sorted(mesh.seams), dtype=np.int64).reshape(-1, 2)
    verts = np.ascontiguousarray(mesh.verts, dtype=np.float64)
    cap_idx = 3 * len(idx)
    out_offs = np.empty(len(idx) + 1, dtype=np.int64)
    out_idx = np.empty(cap_idx, dtype=np.int64)
    out_used = np.empty(len(verts), dtype=np.int64)
    out_seams = np.empty(max(1, 2 * len(seams)), dtype=np.int64)
    counts = np.zeros(5, dtype=np.int64)
    p64 = ctypes.POINTER(ctypes.c_int64)
    status = L.pz_finalize(len(verts), verts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(faces),
                           offs.ctypes.data_as(p64), idx.ctypes.data_as(p64), len(seams), seams.ctypes.data_as(p64),
                           cfg["planar_tol_m"], cfg["weld_distance_m"], len(idx), cap_idx,
                           out_offs.ctypes.data_as(p64), out_idx.ctypes.data_as(p64), out_used.ctypes.data_as(p64),
                           out_seams.ctypes.data_as(p64), counts.ctypes.data_as(p64))
    if status == -1:
        raise KernelError("degenerate", "face repeats a vertex")
    if status == -2:
        raise KernelError("concave_face")
    if status < 0:
        raise RuntimeError(f"pz_finalize status {status}")
    nf, ni, nu, nsk, coincident = (int(x) for x in counts)
    out = Mesh.__new__(Mesh)
    out.verts = verts[out_used[:nu]]
    flat, o = out_idx[:ni].tolist(), out_offs[:nf + 1].tolist()
    out.faces = [tuple(flat[o[j]:o[j + 1]]) for j in range(nf)]
    out.seams = {(a, b) for a, b in out_seams[:2 * nsk].reshape(-1, 2).tolist()}
    if coincident:
        raise KernelError("coincident_faces")
    return out
