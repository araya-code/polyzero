"""Width-fit threshold w_max (D52 O1, advisor review changes 3-4): the widest inset / bevel width that builds for a
given mesh + selection, from the width-independent prep records (ops.inset_prep / ops.bevel_prep), without running the
op at each trial width.

Every check inset / bevel make on the width is, per record, a closed form in w:
  inset, per face: moved_k = p_k + w c_k (c_k = mm_k / den_k)
    - edge not inverted: |e|^2 + w dot(e, c_i - c_{i-1}) > EPS                         (linear)
    - area kept:         dot(newell(moved), n) = a0 + a1 w + a2 w^2 > EPS               (quadratic)
  bevel, per cut: new vertex = p + w dir (dir = mm/den | u/sine)
    - "one":  w / sine < half                                                            (linear)
    - "many": (w / sine) dot(u, d) < half per check                                      (linear)
    - per face: edge not inverted (linear), as inset;
    - bent faces (> 3 corners): planarity <= planar_tol -- not a closed form: a scalar bisection on that one face
      ("planar" fallback, counted). Its error code is bevel_complex_corner, not too-wide: it never triggers the D22
      clamp, but the D22 bisection counts it as too wide, so w_max includes it (widest width at which the op builds).
The legal set is taken as [0, w*) with w* the FIRST failure over all checks (legality is not proven monotone: a
quadratic may come back above EPS later; those widths are left out -- conservative). w_max = w* (1 - REL_MARGIN):
a width the closed forms say builds, with a margin for float rounding in the kernel's own evaluation.
Width-independent failures (a "raise" prep record) give w_max = None with the code: the op fails at every width.
"""
import math

import numpy as np

from . import ops as _ops, selectors as _selectors
from .mesh import EPS, KernelError, newell

REL_MARGIN = 1e-6


def _edge_limits(old, dirs, out):
    """Edge-inversion limits: new = old + w dirs; dot(e, e + w dc) > EPS for every edge of the loop."""
    n = len(old)
    for i in range(n):
        e = old[i] - old[i - 1]
        s = float(np.dot(e, dirs[i] - dirs[i - 1]))
        base = float(np.dot(e, e)) - EPS
        if s < 0:
            out.append(base / -s)


def _quad_first_root(a0, a1, a2):
    """Smallest w > 0 with a0 + a1 w + a2 w^2 <= 0, given a0 > 0 (inf if none)."""
    if a0 <= 0:
        return 0.0
    if abs(a2) < 1e-300:
        return -a0 / a1 if a1 < 0 else math.inf
    disc = a1 * a1 - 4 * a2 * a0
    if disc < 0:
        return math.inf  # never reaches zero (a2 > 0 here, since a0 > 0)
    r = math.sqrt(disc)
    roots = sorted(x for x in ((-a1 - r) / (2 * a2), (-a1 + r) / (2 * a2)) if x > 0)
    return roots[0] if roots else math.inf


def inset_wmax(prep):
    """(w_max or None, info) from ops.inset_prep records."""
    limits = []
    for rec in prep:
        if isinstance(rec[0], str):
            return None, {"raise": rec[1]}
        _, face, points, normal, corners = rec
        dirs = np.array([mm / den for mm, den in corners])
        _edge_limits(points, dirs, limits)
        nxt_p, nxt_c = np.roll(points, -1, axis=0), np.roll(dirs, -1, axis=0)
        a0 = float(np.dot(newell(points), normal)) - EPS
        a1 = float(np.dot((np.cross(points, nxt_c) + np.cross(dirs, nxt_p)).sum(axis=0), normal))
        a2 = float(np.dot(np.cross(dirs, nxt_c).sum(axis=0), normal))
        limits.append(_quad_first_root(a0, a1, a2))
    w = min(limits, default=math.inf)
    return w * (1 - REL_MARGIN), {"closed": len(limits)}


def _planar_ok(points, tol):
    normal = newell(points)
    length = np.linalg.norm(normal)
    return length >= EPS and np.abs((points - points.mean(axis=0)) @ (normal / length)).max() <= tol


def bevel_wmax(mesh, selected, prep, cfg, steps=48):
    """(w_max or None, info) from ops.bevel_prep records (same mesh + selection)."""
    limits, dirs, bent = [], {}, set()
    v = p = None
    for rec in prep:
        kind = rec[0]
        if kind == "raise":
            return None, {"raise": rec[1]}
        if kind == "vertex":
            _, v, p = rec
            continue
        if kind == "corner":
            _, mm, den, faces = rec
            d = mm / den
        elif kind == "one":
            _, u, sine, half, faces = rec
            d = u / sine
            limits.append(half * sine)
        else:
            _, u, sine, checks, faces = rec
            d = u / sine
            for direction, half in checks:
                s = float(np.dot(d, direction))
                if s > 0:
                    limits.append(half / s)
            bent.update(faces)
        for face in faces:
            dirs[face, v] = d
    zero = np.zeros(3)
    loops = {}
    for i, face in enumerate(mesh.faces):
        if not any((i, x) in dirs for x in face):
            continue
        old = mesh.points(face)
        dd = np.array([dirs.get((i, x), zero) for x in face])
        _edge_limits(old, dd, limits)
        if i in bent and len(face) > 3:
            loops[i] = (old, dd)
    w = min(limits, default=math.inf)
    info = {"closed": len(limits), "planar_faces": len(loops), "planar_bisect": 0}
    tol = cfg["planar_tol_m"]
    if loops and math.isfinite(w):
        top = w * (1 - REL_MARGIN)
        bad = [k for k, (old, dd) in loops.items() if not _planar_ok(old + top * dd, tol)]
        if bad:  # first width at which a bent face stops being planar: scalar bisection on those faces only
            info["planar_bisect"] = len(bad)
            low, high = 0.0, top
            for _ in range(steps):
                mid = (low + high) / 2
                if all(_planar_ok(loops[k][0] + mid * loops[k][1], tol) for k in bad):
                    low = mid
                else:
                    high = mid
            return low, info
    elif loops:
        info["planar_unbounded"] = len(loops)
    return w * (1 - REL_MARGIN), info


def op_wmax(mesh, kind, selector, cfg):
    """(w_max or None, info) for an inset / extrude-inset (faces selector) or bevel (edges selector) on this mesh.
    The same selection and prep the kernel computes (build._apply); an empty selection gives (None, {"empty": 1})."""
    try:
        if kind == "bevel":
            chosen = _selectors.edges(mesh, selector, cfg)
            return bevel_wmax(mesh, chosen, _ops.bevel_prep(mesh, chosen), cfg)
        chosen = _selectors.faces(mesh, selector, cfg)
        return inset_wmax(_ops.inset_prep(mesh, chosen))
    except KernelError as e:
        if e.code == "empty_selection":
            return None, {"empty": 1}
        return None, {"raise": e.code}


__all__ = ["REL_MARGIN", "bevel_wmax", "inset_wmax", "op_wmax"]
