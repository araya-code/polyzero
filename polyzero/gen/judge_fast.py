"""D56/D57 geometry and shared Judge cross-checks."""

import hashlib
import json
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

import numpy as np

from ..judge import hidden
from ..render.rig import project

CANARY_OFFSET = 2_000_000
NEAR = 0.9
XCHECK_MOD = 32
HIDDEN_LIMITS = (("enclosed_area", "max_enclosed_area_fraction"), ("shell", "max_shell_fraction"),
                 ("coincident_shell", "max_coincident_shell_fraction"), ("overlap", "max_same_part_overlap"))
_MEASURES = ContextVar("judge_crosscheck_measures", default=None)


def _main_is(path):
    main = getattr(sys.modules.get("__main__"), "__file__", None)
    return main is not None and Path(main).resolve() == path


def report_caller():
    """Match the installed report module as __main__, including its spawned workers."""
    return _main_is(Path(__file__).resolve().with_name("report.py"))


def candidates_caller():
    return _main_is(Path(__file__).resolve().parents[2] / "scripts" / "build_dataset_v0.py")


# Measure resolves these helpers in the frozen Judge module at call time.
_ORIGINALS = {name: getattr(hidden, name) for name in ("_distances", "_distance", "_winding", "visible_points")}
_BACKEND = "numpy"


def backend():
    return _BACKEND


def set_backend(name):
    """Opt in to exact geometry from the generator report or dataset candidates."""
    global _BACKEND
    if name == "native":
        if not (report_caller() or candidates_caller()):
            raise PermissionError("native hidden geometry is for polyzero.gen.report and "
                                  "scripts/build_dataset_v0.py (D56/D57)")
        from .. import native
        if native.lib() is None:
            raise RuntimeError(f"native hidden geometry unavailable: {native.why_not()}")
        hidden._distances = _native_distances
        hidden._distance = _native_distance
        hidden._winding = _native_winding
        hidden.visible_points = _visible_points
    elif name == "numpy":
        vars(hidden).update(_ORIGINALS)
    else:
        raise ValueError(f"unknown hidden geometry backend: {name!r}")
    _BACKEND = name


def _native_distance(points, tri):
    return _native_distances(points, tri).min(1)


def _winding_sum(a, b, c, cross_bc, la, lb, lc):
    det = np.einsum("mkj,mkj->mk", a, cross_bc)
    den = (la * lb * lc + np.einsum("mkj,mkj->mk", a, b) * lc
           + np.einsum("mkj,mkj->mk", b, c) * la + np.einsum("mkj,mkj->mk", c, a) * lb)
    return (2 * np.arctan2(det, den)).sum(1) / (4 * np.pi)


def _native_inputs(points, tri):
    # Bound all distance intermediates, including the edge/normal dot of the projected foot after
    # division by the floored normal length squared. Keep NumPy's reference layout for strided inputs.
    return (points.dtype == tri.dtype == np.float64
            and points.flags.c_contiguous and tri.flags.c_contiguous
            and points.flags.aligned and tri.flags.aligned
            and np.all(np.abs(points) <= 1e25) and np.all(np.abs(tri) <= 1e25))


def _native_winding(points, tri):
    if not _native_inputs(points, tri):
        return _ORIGINALS["_winding"](points, tri)
    from ..native import hidden_winding_vectors
    vectors, lengths = hidden_winding_vectors(points, tri)
    return _winding_sum(*vectors, *lengths)


def _native_distances(points, tri, overlap=False):
    if not _native_inputs(points, tri):
        return _ORIGINALS["_distances"](points, tri, overlap)
    from ..native import hidden_distances
    dist, inside = hidden_distances(points, tri)
    return (dist, inside) if overlap else dist


def _visible_points(soup, points, owner, shell, views, res, cfg, dev=None):
    tri, n = soup["verts"], len(soup["verts"])
    depth, ids = hidden.rasterise(soup, views, res, cfg, dev)
    depth, ids = depth.cpu().numpy(), ids.cpu().numpy()
    seen = np.zeros(len(points), bool)
    sample_shell = shell[owner]
    for k, v in enumerate(views):
        facing = (soup["normal"] @ v["back"] > 0)[owner]
        active = np.flatnonzero(facing & ~seen)
        if not len(active):
            continue
        # Keep the same projection shape for NumPy's matrix-vector arithmetic. Only the
        # subsequent pixel and depth lookups can omit back-facing and already seen points.
        (x,), (y,), (z,) = project(points, [v], res)
        x, y = x[active], y[active]
        inside = (x >= 0) & (x < res) & (y >= 0) & (y < res)
        active = active[inside]
        iy, ix = y[inside].astype(int), x[inside].astype(int)
        eps = cfg["hidden"]["depth_eps_px"] * 2 * v["half"] / res
        at = ids[k][iy, ix]
        mine = (at == owner[active]) | (at < 0)
        same_shell = shell[np.maximum(at, 0)] == sample_shell[active]
        seen[active] = mine | (same_shell & (z[active] <= depth[k][iy, ix] + eps))
    small_seen = np.zeros(n, bool)
    centroid = tri.mean(1)
    cx, cy, cz = project(centroid, views, res)
    for k, v in enumerate(views):  # the v0 sub-pixel rule, for the whole triangle; not edge-on (v0 let a large
        # face seen exactly edge-on count as sub-pixel when float noise made it "facing")
        corners = project(tri.reshape(-1, 3), [v], res)
        x, y = corners[0][0].reshape(n, 3), corners[1][0].reshape(n, 3)
        small = np.abs((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0])
                       - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])) / 2 < cfg["hidden"]["subpixel_area_px2"]
        inside = (cx[k] >= 0) & (cx[k] < res) & (cy[k] >= 0) & (cy[k] < res)
        zb = depth[k][np.clip(cy[k].astype(int), 0, res - 1), np.clip(cx[k].astype(int), 0, res - 1)]
        ok = (soup["normal"] @ v["back"] > cfg["hidden"]["subpixel_min_facing"]) & small & inside & (cz[k] <= zb + cfg["hidden"]["depth_eps_px"] * 2 * v["half"] / res)
        small_seen |= ok
    return seen | small_seen[owner]


def _install_observer():
    measure = hidden.measure
    if getattr(measure, "_pz_recorded", False):
        return

    @wraps(measure)
    def recorded(parts, cfg, dev=None):
        result = measure(parts, cfg, dev)
        record_measure(result)
        return result

    recorded._pz_recorded = True
    hidden.measure = recorded


@contextmanager
def collect_measures():
    _install_observer()
    measures = []
    token = _MEASURES.set(measures)
    try:
        yield measures
    finally:
        _MEASURES.reset(token)


def record_measure(result):
    measures = _MEASURES.get()
    if measures is not None:
        measures.append(result)


def xcheck_by_job(job):
    """Sample by job (independent of worker order) and always select canary-stream jobs."""
    k, b, p, s = job[:4]
    return s >= CANARY_OFFSET or int(hashlib.sha256(json.dumps([k, b, p, s]).encode()).hexdigest(), 16) % XCHECK_MOD == 0


def near_limit(measures, cfg):
    h = cfg["hidden"]
    return any(m[key] >= NEAR * h[lim] for m in measures for key, lim in HIDDEN_LIMITS)


def with_job(err, job):
    from ..render import raster
    tag = f"{job[:4]}"
    msg = str(err)
    return err if tag in msg else raster.RasterMismatch(f"{msg} (job {tag})")


def _run(run, job):
    with collect_measures() as measures:
        return run(job, measures), measures


def _both(run, job):
    from ..render import raster
    geometry = backend()
    raster.set_backend("both")
    set_backend("numpy")
    try:
        return _run(run, job)
    finally:
        set_backend(geometry)
        raster.set_backend("native")


def _compare(row, ref, job, timing_fields):
    from ..render import raster

    def payload(r):
        return json.dumps({k: v for k, v in r.items() if k not in timing_fields}, sort_keys=True)

    if payload(row) != payload(ref):
        raise raster.RasterMismatch(f"row differs on torch: {job[:4]}")


def _compare_measures(measures, ref_measures, job):
    from ..render import raster
    if json.dumps(measures, sort_keys=True) != json.dumps(ref_measures, sort_keys=True):
        raise raster.RasterMismatch(f"hidden measures differ on NumPy: {job[:4]}")


def evaluate(job, run, cfg, *, pass_field, force=False, timing_fields=()):
    """Return (row, cross-check reason). The reference run compares native/torch raster buffers."""
    from ..render import raster
    try:
        if raster.backend() == "torch":
            return _run(run, job)[0], None
        compare_geometry = backend() == "native"
        if force or xcheck_by_job(job):
            ref, ref_measures = _both(run, job)
            if compare_geometry:
                row, measures = _run(run, job)
                _compare(row, ref, job, timing_fields)
                _compare_measures(measures, ref_measures, job)
            return ref, "canary" if force or job[3] >= CANARY_OFFSET else "hash"
        row, measures = _run(run, job)
        if row.get(pass_field) and near_limit(measures, cfg):
            ref, ref_measures = _both(run, job)
            _compare(row, ref, job, timing_fields)
            if compare_geometry:
                _compare_measures(measures, ref_measures, job)
            return row, "near_limit"
        return row, None
    except raster.RasterMismatch as exc:
        tagged = with_job(exc, job)
        if tagged is exc:
            raise
        raise tagged from None
