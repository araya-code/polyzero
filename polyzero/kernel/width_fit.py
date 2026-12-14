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
from .mesh import EPS, KernelError, _cross, newell

REL_MARGIN = 1e-6


def _edge_limits(old, dirs, out):
    """Edge-inversion limits: new = old + w dirs; dot(e, e + w dc) > EPS for every edge of the loop."""
    n = len(old)
    for i in range(n):
        e = old[i] - old[i - 1]
        s = float(np.dot(e, dirs[i] - dirs[i - 1]))
        base = float(np.dot(e, e)) - EPS
        if base <= 0:      # the edge already fails at width 0: the op fails at every width
            out.append(0.0)
        elif s < 0:
            out.append(base / -s)


def _quad_first_root(a0, a1, a2):
    """Smallest w > 0 with a0 + a1 w + a2 w^2 <= 0, given a0 > 0 (inf if none). Numerically stable form
    (q = -(a1 + sign(a1) sqrt(disc)) / 2, roots q / a2 and a0 / q); a2 negligible against a1^2 / a0 -> linear."""
    if a0 <= 0:
        return 0.0
    if abs(a2) * a0 <= 1e-12 * a1 * a1 or a2 == 0.0:
        return -a0 / a1 if a1 < 0 else math.inf
    disc = a1 * a1 - 4 * a2 * a0
    if disc < 0:
        return math.inf  # never reaches zero (a2 > 0 here, since a0 > 0)
    q = -(a1 + math.copysign(math.sqrt(disc), a1)) / 2
    roots = [x for x in ((q / a2) if a2 else math.inf, (a0 / q) if q else math.inf) if x > 0]
    return min(roots) if roots else math.inf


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


def _planar_batch(groups, xs, tol):
    """_planar_ok of every loop at every width in xs, all at once: (len(xs),) bools, True = every loop planar.
    groups: [(old (F, n, 3), dd (F, n, 3))], loops grouped by corner count. Same arithmetic as _planar_ok;
    tests/test_width_fit.py and scripts/o1_wmax_check.py --planar-equal hold it equal to the scalar path."""
    xs = np.asarray(xs, dtype=float)
    good = np.ones(len(xs), dtype=bool)
    for old, dd in groups:
        pts = old[None] + xs[:, None, None, None] * dd[None]                    # (m, F, n, 3)
        normal = _cross(pts, np.concatenate((pts[:, :, 1:], pts[:, :, :1]), axis=2)).sum(axis=2)  # (m, F, 3)
        length = np.sqrt((normal * normal).sum(axis=-1))
        safe = np.where(length >= EPS, length, 1.0)
        dev = np.abs(((pts - pts.mean(axis=2, keepdims=True)) * (normal / safe[..., None])[:, :, None]).sum(axis=-1))
        good &= ((length >= EPS) & (dev.max(axis=-1) <= tol)).all(axis=1)
    return good


def bevel_wmax(mesh, selected, prep, cfg, w_top=None, samples=(), steps=48, grid=64, vector=True):
    """(w_max or None, info) from ops.bevel_prep records (same mesh + selection).

    Bent faces (planarity, not a closed form; monotone in w is not proven): the checked range is (0, top] with
    top = min(closed-form w, w_top) (w_top = the largest decodable width; without it an unbounded w cannot be
    checked and is returned with info "planar_unbounded"); `grid` uniform points + `samples` (e.g. bin edges) are
    tested in order, and the first failing bracket is bisected (`steps`): w_max = the last width found planar."""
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
    w = min(limits, default=math.inf) * (1 - REL_MARGIN)
    info = {"closed": len(limits), "planar_faces": len(loops), "planar_bisect": 0}
    if not loops:
        return w, info
    top = min(w, w_top) if w_top is not None else w
    if not math.isfinite(top):
        info["planar_unbounded"] = len(loops)
        return w, info
    tol = cfg["planar_tol_m"]

    points = sorted({top * k / grid for k in range(1, grid + 1)} | {x for x in samples if 0 < x <= top})
    if vector:  # same decisions, all widths x faces at once (vector=False: the scalar reference path)
        by_n = {}
        for old, dd in loops.values():
            by_n.setdefault(len(old), ([], []))
            by_n[len(old)][0].append(old)
            by_n[len(old)][1].append(dd)
        groups = [(np.array(o), np.array(d)) for o, d in by_n.values()]

        def ok(x):
            return bool(_planar_batch(groups, [x], tol)[0])
        fine = _planar_batch(groups, points, tol)
        first = int(np.argmin(fine)) if not fine.all() else len(points)
    else:
        def ok(x):
            return all(_planar_ok(old + x * dd, tol) for old, dd in loops.values())
        first = next((i for i, x in enumerate(points) if not ok(x)), len(points))
    if first < len(points):  # bisect the first failing bracket
        info["planar_bisect"] = 1
        low, high = (points[first - 1] if first else 0.0), points[first]
        for _ in range(steps):
            mid = (low + high) / 2
            if ok(mid):
                low = mid
            else:
                high = mid
        return low, info
    return (w if top == w else top), info


def op_wmax(mesh, kind, selector, cfg, w_top=None, samples=(), vector=True):
    """(w_max or None, info) for an inset / extrude-inset (faces selector) or bevel (edges selector) on this mesh.
    The same selection and prep the kernel computes (build._apply); an empty selection gives (None, {"empty": 1}).
    w_top / samples: the decodable width range and probe widths for the bevel planarity check (bevel_wmax);
    vector=False runs that check on the scalar reference path."""
    try:
        if kind == "bevel":
            chosen = _selectors.edges(mesh, selector, cfg)
            return bevel_wmax(mesh, chosen, _ops.bevel_prep(mesh, chosen), cfg, w_top, samples, vector=vector)
        chosen = _selectors.faces(mesh, selector, cfg)
        return inset_wmax(_ops.inset_prep(mesh, chosen))
    except KernelError as e:
        if e.code == "empty_selection":
            return None, {"empty": 1}
        return None, {"raise": e.code}


__all__ = ["REL_MARGIN", "bevel_wmax", "inset_wmax", "op_wmax"]
