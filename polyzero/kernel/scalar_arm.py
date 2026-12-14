"""D52 O2 control arm (9(vi)): a pure-Python scalar port of native/src/kernel.rs + finalize.rs, written op by op
with the same algorithm and the same float operations in the same order (Python floats are IEEE doubles; math.sqrt /
acos / sin / atan2 are the glibc functions Rust calls; lstsq calls the same numpy LAPACK dgelsd). It must give the
Rust arm's bytes (and so the numpy kernel's). It exists to decide whether Rust earns its place: Rust is kept only if
it beats THIS by >= 2x on the pre-registered unit (D52 amendment O2 (2)). Search harness only; the numpy kernel
stays the reference.
"""
import ctypes
import math
from collections import Counter

import numpy as np

from .mesh import EPS, KernelError, Mesh

_DEG = 180.0 / math.pi
_BAND = 1e-15  # = kernel.rs BLAS_BAND


class _Fallback(Exception):
    pass


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(s, a):
    return (s * a[0], s * a[1], s * a[2])


def _div(a, s):
    return (a[0] / s, a[1] / s, a[2] / s)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _edge(a, b):
    return (a, b) if a < b else (b, a)


def _newell(pts):
    n = len(pts)
    s = _cross(pts[0], pts[1 % n])
    for k in range(1, n):
        s = _add(s, _cross(pts[k], pts[(k + 1) % n]))
    return s


def _unit(v):
    length = _norm(v)
    if length < EPS:
        raise KernelError("degenerate", "zero-length direction")
    return _div(v, length)


def _mag(r, u):
    return abs(r[0] * u[0]) + abs(r[1] * u[1]) + abs(r[2] * u[2])


class _M:
    __slots__ = ("v", "f", "seams")

    def __init__(self, v, f, seams):
        self.v, self.f, self.seams = v, f, seams

    def normal(self, i):
        v = self.v
        return _unit(_newell([v[j] for j in self.f[i]]))

    def edge_faces(self):
        out = {}
        for i, face in enumerate(self.f):
            n = len(face)
            for k in range(n):
                out.setdefault(_edge(face[k], face[(k + 1) % n]), []).append(i)
        return out


def _bounds(v):
    low, high = list(v[0]), list(v[0])
    for p in v[1:]:
        for c in range(3):
            if p[c] < low[c]:
                low[c] = p[c]
            if p[c] > high[c]:
                high[c] = p[c]
    return low, high


# ---------------------------------------------------------------- selectors

_DIRS = [(2, 1.0), (2, -1.0), (0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0)]
_FACE_SEL = ["all", "side", "top", "bottom", "side_+x", "side_-x", "side_+y", "side_-y"]


def _facing(m, d, cos):
    axis, sign = _DIRS[d]
    return [i for i in range(len(m.f)) if sign * m.normal(i)[axis] >= cos]


def _sel_faces(m, sel, cos):
    if sel == 0:
        out = list(range(len(m.f)))
    elif sel == 1:
        top = _facing(m, 0, cos)
        caps = set(top) | set(_facing(m, 1, cos))
        out = [i for i in range(len(m.f)) if i not in caps]
    else:
        out = _facing(m, sel - 2, cos)
    if not out:
        raise KernelError("empty_selection", _FACE_SEL[sel])
    return out


def _sel_edges(m, sel, arg, cos, weld):
    by_edge = m.edge_faces()
    if sel == 0:
        out = set(by_edge)
    elif sel in (1, 2):
        region = set(_sel_faces(m, 2 if sel == 1 else 3, cos))
        out = {e for e, fs in by_edge.items() if sum(1 for f in fs if f in region) == 1}
    else:
        z = [p[2] for p in m.v]
        level, lv, prev = [0] * len(z), -1, None
        for i in sorted(range(len(z)), key=lambda i: (z[i], i)):
            if prev is None or z[i] - prev > weld:
                lv += 1
            prev = z[i]
            level[i] = lv
        out = {(a, b) for a, b in by_edge if level[a] == arg and arg == level[b]}
    if not out:
        name = ["all", "top_ring", "bottom_ring"][sel] if sel < 3 else f"ring_{arg}"
        raise KernelError("empty_selection", name)
    return out


# ---------------------------------------------------------------- loopcut / taper

def _bisect(m, axis, value, weld):
    verts = list(m.v)
    d = [p[axis] - value for p in m.v]
    d = [0.0 if abs(x) <= weld else x for x in d]
    new, seams = {}, set(m.seams)
    for a, b in sorted(m.edge_faces()):
        da, db = d[a], d[b]
        if da * db < 0:
            t = da / (da - db)
            new[a, b] = len(verts)
            va, vb = m.v[a], m.v[b]
            verts.append(_add(va, _scale(t, _sub(vb, va))))
            d.append(0.0)
            if (a, b) in seams:
                seams.remove((a, b))
                seams.add(_edge(a, new[a, b]))
                seams.add(_edge(new[a, b], b))
    faces, cut = [], 0
    for face in m.f:
        n = len(face)
        lp = []
        for k in range(n):
            a, b = face[k], face[(k + 1) % n]
            lp.append(a)
            x = new.get(_edge(a, b))
            if x is not None:
                lp.append(x)
        if any(d[i] < 0 for i in lp) and any(d[i] > 0 for i in lp):
            faces.append([i for i in lp if d[i] <= 0])
            faces.append([i for i in lp if d[i] >= 0])
            cut += 1
        else:
            faces.append(lp)
    return _M(verts, faces, seams), cut


def _loopcut(m, axis, position, weld):
    low = high = m.v[0][axis]
    for p in m.v[1:]:
        if p[axis] < low:
            low = p[axis]
        if p[axis] > high:
            high = p[axis]
    out, cut = _bisect(m, axis, low + position * (high - low), weld)
    if not cut:
        raise KernelError("no_cut", "")
    return out


def _taper(m, a, factor):
    low, high = _bounds(m.v)
    if high[a] - low[a] < EPS:
        raise KernelError("flat", "xyz"[a])
    verts = []
    for p in m.v:
        s = 1.0 + (factor - 1.0) * (p[a] - low[a]) / (high[a] - low[a])
        q = list(p)
        for b in range(3):
            if b != a:
                centre = (low[b] + high[b]) / 2.0
                q[b] = centre + (p[b] - centre) * s
        verts.append(tuple(q))
    return _M(verts, [list(f) for f in m.f], set(m.seams))


# ---------------------------------------------------------------- inset

def _inset_prep(m, selected):
    out = []
    for i in selected:
        try:
            face = m.f[i]
            points = [m.v[j] for j in face]
            normal = m.normal(i)
            n = len(face)
            corners = []
            for k in range(n):
                point, before, after = points[k], points[k - 1], points[(k + 1) % n]
                m1 = _cross(normal, _unit(_sub(point, before)))
                m2 = _cross(normal, _unit(_sub(after, point)))
                den = 1.0 + _dot(m1, m2)
                if den < 1e-6:
                    raise KernelError("degenerate", "corner folds back")
                corners.append((_add(m1, m2), den))
        except KernelError as e:
            out.append(e)
            return out
        out.append((i, face, points, normal, corners))
    return out


def _not_inverted(old, new, code):
    for i in range(len(old)):
        if _dot(_sub(old[i], old[i - 1]), _sub(new[i], new[i - 1])) <= EPS:
            raise KernelError(code, "")


def _inset(m, width, prep):
    verts = list(m.v)
    faces = [list(f) for f in m.f]
    inner = []
    for rec in prep:
        if isinstance(rec, KernelError):
            raise KernelError(rec.code, rec.detail)
        i, face, points, normal, corners = rec
        n = len(face)
        moved = [_add(points[k], _div(_scale(width, mm), den)) for k, (mm, den) in enumerate(corners)]
        _not_inverted(points, moved, "inset_too_wide")
        if _dot(_newell(moved), normal) <= EPS:
            raise KernelError("inset_too_wide", "")
        base = len(verts)
        verts += moved
        faces[i] = [base + k for k in range(n)]
        inner.append(i)
        for k in range(n):
            k1 = (k + 1) % n
            faces.append([face[k], face[k1], base + k1, base + k])
    return _M(verts, faces, set(m.seams)), inner


# ---------------------------------------------------------------- bevel

def _around(m):
    corners, order = {}, []
    for i, face in enumerate(m.f):
        n = len(face)
        for k in range(n):
            v = face[k]
            if v not in corners:
                corners[v] = {}
                order.append(v)
            corners[v][face[(k + 1) % n]] = (i, face[k - 1], face[(k + 1) % n])
    out = []
    for v in order:
        by_next = corners[v]
        ring = [by_next[min(by_next)]]
        while len(ring) < len(by_next):
            following = by_next.get(ring[-1][1])
            if following is None or following in ring:
                raise KernelError("non_manifold", "faces around a vertex do not form a fan")
            ring.append(following)
        out.append((v, ring))
    out.sort(key=lambda x: x[0])
    return out


def _acos(x):
    return math.acos(-1.0 if x < -1.0 else 1.0 if x > 1.0 else x)


def _bevel_prep(m, selected):
    out = []
    try:
        around = _around(m)
    except KernelError as e:
        return [e]
    for v, ring in around:
        cuts = [k for k, c in enumerate(ring) if _edge(v, c[1]) in selected]
        if not cuts:
            continue
        if len(cuts) == 1:
            out.append(KernelError("bevel_open_end", ""))
            return out
        n = len(ring)
        p = m.v[v]
        out.append(("vertex", v, p))
        for k, cut in enumerate(cuts):
            start = (cuts[k - 1] + 1) % n
            run = [ring[(start + j) % n] for j in range((cut - start) % n + 1)]
            a, b = run[0][2], run[-1][1]
            inside = [c[1] for c in run[:-1]]
            faces = [c[0] for c in run]
            try:
                va, vb = m.v[a], m.v[b]
                if not inside:
                    normal = m.normal(run[0][0])
                    m1 = _cross(normal, _unit(_sub(p, vb)))
                    m2 = _cross(normal, _unit(_sub(va, p)))
                    den = 1.0 + _dot(m1, m2)
                    if den < 1e-6:
                        raise KernelError("degenerate", "corner folds back")
                    out.append(("corner", _add(m1, m2), den, faces))
                elif len(inside) == 1:
                    along = _sub(m.v[inside[0]], p)
                    u = _unit(along)
                    a0 = _acos(_dot(u, _unit(_sub(va, p))))
                    a1 = _acos(_dot(u, _unit(_sub(vb, p))))
                    sine = math.sin((a0 + a1) / 2.0)
                    if sine < 1e-6:
                        raise KernelError("bevel_too_wide", "")
                    out.append(("one", u, sine, 0.5 * _norm(along), faces))
                else:
                    units = [_unit(_sub(m.v[x], p)) for x in inside]
                    total = units[0]
                    for d in units[1:]:
                        total = _add(total, d)
                    if _norm(total) < 1e-6:
                        raise KernelError("bevel_complex_corner", "edges cancel out")
                    u = _div(total, _norm(total))
                    lo = _dot(u, units[0])
                    for d in units[1:]:
                        x = _dot(u, d)
                        if x < lo:
                            lo = x
                    if lo <= 0.1:
                        raise KernelError("bevel_complex_corner", "edges spread too wide")
                    a0 = _acos(_dot(u, _unit(_sub(va, p))))
                    a1 = _acos(_dot(u, _unit(_sub(vb, p))))
                    sine = math.sin((a0 + a1) / 2.0)
                    if sine < 1e-6:
                        raise KernelError("bevel_too_wide", "")
                    checks = [(d, 0.5 * _norm(_sub(m.v[x], p))) for x, d in zip(inside, units)]
                    out.append(("many", u, sine, checks, faces))
            except KernelError as e:
                out.append(e)
                return out
    return out


def _bevel(m, selected, width, segments, tol, prep):
    verts = list(m.v)
    bent, corner, sectors, middle = set(), {}, {}, {}
    v = p = None
    for rec in prep:
        if isinstance(rec, KernelError):
            raise KernelError(rec.code, rec.detail)
        kind = rec[0]
        if kind == "vertex":
            _, v, p = rec
            sectors[v] = []
            continue
        if kind == "corner":
            _, mm, den, faces = rec
            position = _add(p, _div(_scale(width, mm), den))
        elif kind == "one":
            _, u, sine, half, faces = rec
            if width / sine >= half:
                raise KernelError("bevel_too_wide", "")
            position = _add(p, _scale(width / sine, u))
        else:
            _, u, sine, checks, faces = rec
            position = _add(p, _scale(width / sine, u))
            if any(_dot(_sub(position, p), d) >= half for d, half in checks):
                raise KernelError("bevel_too_wide", "")
            bent.update(faces)
        new = len(verts)
        verts.append(position)
        sectors[v].append(new)
        for face in faces:
            corner[face, v] = new
    faces = []
    for i, face in enumerate(m.f):
        moved = [corner.get((i, x), x) for x in face]
        new_points = [verts[k] for k in moved]
        _not_inverted([m.v[x] for x in face], new_points, "bevel_too_wide")
        if i in bent and len(moved) > 3:
            nrm = _newell(new_points)
            length = _norm(nrm)
            if length < EPS:
                bad = True
            else:
                k = float(len(new_points))
                mean = new_points[0]
                for q in new_points[1:]:
                    mean = _add(mean, q)
                mean = _div(mean, k)
                un = _div(nrm, length)
                dev, nan = -math.inf, False
                for q in new_points:
                    r = _sub(q, mean)
                    x = abs(_dot(r, un))
                    if abs(x - tol) <= _BAND * _mag(r, un):
                        raise _Fallback("planar band")
                    nan |= x != x
                    if x > dev:
                        dev = x
                bad = (not nan) and dev > tol
            if bad:
                raise KernelError("bevel_complex_corner", "face would bend")
        faces.append(moved)

    def mid(v, a, b):
        key = (v, min(a, b), max(a, b))
        got = middle.get(key)
        if got is not None:
            return got
        q = _add(_add(_scale(0.25, verts[a]), _scale(0.5, m.v[v])), _scale(0.25, verts[b]))
        middle[key] = len(verts)
        verts.append(q)
        return middle[key]

    owner = {}
    for i, f in enumerate(m.f):
        n = len(f)
        for k in range(n):
            owner[f[k], f[(k + 1) % n]] = i
    for u, v in sorted(selected):
        f, g = owner.get((u, v)), owner.get((v, u))
        if f is None or g is None:
            raise _Fallback("bevel owner")
        try:
            fu, fv, gu, gv = corner[f, u], corner[f, v], corner[g, u], corner[g, v]
        except KeyError:
            raise _Fallback("bevel corner") from None
        if segments == 1:
            faces.append([fv, fu, gu, gv])
        else:
            mu = mid(u, fu, gu)
            mv = mid(v, fv, gv)
            faces.append([fv, fu, mu, mv])
            faces.append([mv, mu, gu, gv])
    for v, ids in sorted(sectors.items()):
        if len(ids) < 3:
            continue
        if segments == 1:
            faces.append(list(ids))
        else:
            lp = []
            for k, a in enumerate(ids):
                lp.append(a)
                lp.append(mid(v, a, ids[(k + 1) % len(ids)]))
            s = _add((0.0, 0.0, 0.0), verts[lp[0]])
            for k in lp[1:]:
                s = _add(s, verts[k])
            centre = len(verts)
            verts.append(_div(s, float(len(lp))))
            n = len(lp)
            for k in range(n):
                faces.append([centre, lp[k], lp[(k + 1) % n]])
    by_edge = m.edge_faces()
    seams = set()
    for a, b in m.seams:
        if (a, b) not in selected:
            fs = by_edge.get((a, b))
            if fs is None:
                raise _Fallback("bevel seam")
            f = fs[0]
            seams.add(_edge(corner.get((f, a), a), corner.get((f, b), b)))
    return _M(verts, faces, seams)


# ---------------------------------------------------------------- extrude

_GELSD = None


def _gelsd():
    global _GELSD
    if _GELSD is None:
        from .. import native
        addr = native._gelsd_address()
        if not addr:
            _GELSD = False
        else:
            I, D = ctypes.c_int64, ctypes.c_double
            pI, pD = ctypes.POINTER(I), ctypes.POINTER(D)
            _GELSD = ctypes.CFUNCTYPE(None, pI, pI, pI, pD, pI, pD, pI, pD, pD, pI, pD, pI, pI, pI)(addr)
    return _GELSD


def _lstsq3(rows, b, rcond):
    """np.linalg.lstsq(rows, full(m, b), rcond)[0] through numpy's own dgelsd, as kernel.rs lstsq3."""
    f = _gelsd()
    if not f:
        raise _Fallback("no lapack")
    I, D = ctypes.c_int64, ctypes.c_double
    m = len(rows)
    ldb = max(m, 3, 1)
    a = (D * (3 * m))()
    for i, r in enumerate(rows):
        a[i], a[m + i], a[2 * m + i] = r[0], r[1], r[2]
    bb = (D * ldb)()
    for i in range(m):
        bb[i] = b
    s = (D * max(min(m, 3), 1))()
    M, N, NR, LDA, LDB, RC = I(m), I(3), I(1), I(max(m, 1)), I(ldb), D(rcond)
    rank, info, wq, iq, q = I(0), I(0), D(0.0), I(0), I(-1)
    f(M, N, NR, a, LDA, bb, LDB, s, RC, rank, wq, q, iq, info)
    if info.value:
        raise _Fallback("gelsd query")
    lwork = int(wq.value)
    work = (D * max(lwork, 1))()
    iwork = (I * max(iq.value, 1))()
    f(M, N, NR, a, LDA, bb, LDB, s, RC, rank, work, I(lwork), iwork, info)
    if info.value:
        raise _Fallback("gelsd did not converge")
    return (bb[0], bb[1], bb[2])


def _regions(m, selected):
    chosen = set(selected)
    neighbours = {i: set() for i in selected}
    for fs in m.edge_faces().values():
        for a in fs:
            for b in fs:
                if a != b and a in chosen and b in chosen:
                    neighbours[a].add(b)
    seen, out = set(), []
    for start in selected:
        if start in seen:
            continue
        group, todo = [], [start]
        seen.add(start)
        while todo:
            i = todo.pop()
            group.append(i)
            for j in sorted(neighbours[i]):
                if j not in seen:
                    seen.add(j)
                    todo.append(j)
        out.append(sorted(group))
    return out


def _extrude(m, selected, distance, region, c):
    verts = list(m.v)
    faces = [list(f) for f in m.f]
    owner = {}
    for i, f in enumerate(m.f):
        n = len(f)
        for k in range(n):
            owner[f[k], f[(k + 1) % n]] = i
    groups = _regions(m, selected) if region else [[i] for i in selected]
    for group in groups:
        normals = {}
        for i in group:
            nrm = m.normal(i)
            for v in m.f[i]:
                normals.setdefault(v, []).append(nrm)
        new = {}
        for v in sorted(normals):
            matrix = normals[v]
            d = _lstsq3(matrix, distance, 1e-6)
            thr = c["max_res"] * abs(distance)
            worst, nan = -math.inf, False
            for r in matrix:
                x = abs(_dot(r, d) - distance)
                if abs(x - thr) <= _BAND * _mag(r, d):
                    raise _Fallback("residual band")
                nan |= x != x
                if x > worst:
                    worst = x
            if not nan and worst > thr:
                raise KernelError("opposed_normals", "")
            if _norm(d) > c["max_miter"] * abs(distance):
                raise KernelError("miter_limit", "")
            new[v] = len(verts)
            verts.append(_add(m.v[v], d))
        directed = set()
        for i in group:
            f = m.f[i]
            n = len(f)
            for k in range(n):
                directed.add((f[k], f[(k + 1) % n]))
        starts = [a for a, b in directed if (b, a) not in directed]
        if len(starts) != len(set(starts)):
            raise KernelError("pinched_region", "region touches itself at a corner")
        ingroup = set(group)
        for i in group:
            faces[i] = [new[x] for x in m.f[i]]
        for i in group:
            f = m.f[i]
            n = len(f)
            for k in range(n):
                a, b = f[k], f[(k + 1) % n]
                if (b, a) in directed:
                    continue
                wall = [a, b, new[b], new[a]]
                outside = owner.get((b, a))
                if outside is not None and outside not in ingroup:
                    w = _unit(_newell([verts[x] for x in wall]))
                    if _dot(w, m.normal(outside)) < -0.999:
                        raise KernelError("fold", "wall lies back on the neighbouring face")
                faces.append(wall)
    if distance < 0.0 and len(verts) > len(m.v):
        low, high = _bounds(m.v)
        slack = c["weld"]
        for q in verts[len(m.v):]:
            for k in range(3):
                if q[k] < low[k] - slack or q[k] > high[k] + slack:
                    raise KernelError("pierce", "recess leaves the part's bounding box")
    return _M(verts, faces, set(m.seams))


# ---------------------------------------------------------------- apply

def _too_wide(code):
    return code in ("inset_too_wide", "bevel_too_wide")


def _clamped(width, run):
    try:
        return run(width)
    except KernelError as e:
        if _too_wide(e.code):
            raise _Fallback("too wide") from None
        raise


def _apply(m, op, c):
    """kernel.rs apply: (mesh, empty-selection no-op?)"""
    kind, axis, sel, arg = int(op[0]), int(op[1]), int(op[2]), int(op[3])
    a, segments, region, inset = float(op[4]), int(op[5]), op[6] != 0.0, float(op[7])
    try:
        if kind == 1:
            return _loopcut(m, axis, a, c["weld"]), False
        if kind == 4:
            return _taper(m, axis, a), False
        if kind == 2:
            chosen = _sel_faces(m, sel, c["cos"])
            prep = _inset_prep(m, chosen)
            return _clamped(a, lambda w: _inset(m, w, prep)[0]), False
        if kind == 3:
            chosen = _sel_edges(m, sel, arg, c["cos"], c["weld"])
            prep = _bevel_prep(m, chosen)
            return _clamped(a, lambda w: _bevel(m, chosen, w, segments, c["tol"], prep)), False
        chosen = _sel_faces(m, sel, c["cos"])
        if inset > 0.0:
            prep = _inset_prep(m, chosen)
            m2, inner = _clamped(inset, lambda w: _inset(m, w, prep))
            return _extrude(m2, inner, a, region, c), False
        return _extrude(m, chosen, a, region, c), False
    except KernelError as e:
        if e.code == "empty_selection" and kind in (2, 3, 5):
            return m, True
        raise


# ---------------------------------------------------------------- finalize

def _corner_angles(pts, normal):
    n = len(pts)
    out = []
    for k in range(n):
        a = _sub(pts[(k + 1) % n], pts[k])
        b = _sub(pts[k - 1], pts[k])
        c = _cross(a, b)
        ang = math.atan2(math.sqrt(_dot(c, c)), _dot(a, b)) * _DEG
        x = _dot(c, normal)
        if abs(x + EPS) <= _BAND * _mag(c, normal):
            raise _Fallback("reflex band")
        out.append(360.0 - ang if x < -EPS else ang)
    return out


def _flat_and_convex(pts, tol):
    nrm = _newell(pts)
    length = math.sqrt(_dot(nrm, nrm))
    if length < EPS:
        return False
    normal = _div(nrm, length)
    if len(pts) == 3:
        return True
    k = float(len(pts))
    mean = pts[0]
    for p in pts[1:]:
        mean = _add(mean, p)
    mean = _div(mean, k)
    dev = 0.0
    for p in pts:
        r = _sub(p, mean)
        d = abs(_dot(r, normal))
        if abs(d - tol) <= _BAND * _mag(r, normal):
            raise _Fallback("flat band")
        if d > dev or d != d:
            dev = d
    if dev > tol:
        return False
    ang = _corner_angles(pts, normal)
    top = ang[0]
    for x in ang[1:]:
        if x > top:
            top = x
    return top < 180.0 - 1e-6


def _fan(pts):
    n = len(pts)
    normal = _newell(pts)
    best, best_score = None, -1.0
    for apex in range(n):
        score = 360.0
        for i in range(1, n - 1):
            tri = [pts[apex], pts[(apex + i) % n], pts[(apex + i + 1) % n]]
            if _dot(_newell(tri), normal) <= EPS:
                score = -1.0
                break
            ang = _corner_angles(tri, normal)
            low = ang[0]
            for x in ang[1:]:
                if x < low:
                    low = x
            if low < score:
                score = low
        if score > best_score + 1e-9:
            best, best_score = apex, score
    return best


def _finalize(m, tol, weld):
    nv = len(m.v)
    faces = []
    for face in m.f:
        k = len(face)
        if k < 3 or len(set(face)) != k:
            raise KernelError("degenerate", "face repeats a vertex")
        pts = [m.v[i] for i in face]
        if k == 3 or _flat_and_convex(pts, tol):
            faces.append(list(face))
        else:
            apex = _fan(pts)
            if apex is None:
                raise KernelError("concave_face", "")
            for i in range(1, k - 1):
                faces.append([face[apex], face[(apex + i) % k], face[(apex + i + 1) % k]])
    used = [False] * nv
    for f in faces:
        for i in f:
            used[i] = True
    new_of, verts = [-1] * nv, []
    for old in range(nv):
        if used[old]:
            new_of[old] = len(verts)
            verts.append(m.v[old])
    faces = [[new_of[i] for i in f] for f in faces]
    edges = set()
    for f in faces:
        k = len(f)
        for t in range(k):
            edges.add(_edge(f[t], f[(t + 1) % k]))
    seams = set()
    for a, b in m.seams:
        if not (0 <= a < nv and 0 <= b < nv):
            continue
        na, nb = new_of[a], new_of[b]
        if na < 0 or nb < 0:
            continue
        e = _edge(na, nb)
        if e in edges:
            seams.add(e)
    keys = set()
    for f in faces:
        key = tuple(sorted((round(verts[i][0] / weld), round(verts[i][1] / weld), round(verts[i][2] / weld)) for i in f))
        if key in keys:
            raise KernelError("coincident_faces", "")
        keys.add(key)
    return _M(verts, faces, seams)


# ---------------------------------------------------------------- w_max (width_fit.op_wmax, = wmax.rs)

_REL_MARGIN = 1e-6


def _edge_limits(old, dirs, out):
    n = len(old)
    for i in range(n):
        e = _sub(old[i], old[i - 1])
        s = _dot(e, _sub(dirs[i], dirs[i - 1]))
        base = _dot(e, e) - EPS
        if base <= 0:
            out.append(0.0)
        elif s < 0:
            out.append(base / -s)


def _quad_first_root(a0, a1, a2):
    if a0 <= 0:
        return 0.0
    if abs(a2) * a0 <= 1e-12 * a1 * a1 or a2 == 0.0:
        return -a0 / a1 if a1 < 0 else math.inf
    disc = a1 * a1 - 4 * a2 * a0
    if disc < 0:
        return math.inf
    q = -(a1 + math.copysign(math.sqrt(disc), a1)) / 2
    roots = [x for x in ((q / a2) if a2 else math.inf, (a0 / q) if q else math.inf) if x > 0]
    return min(roots) if roots else math.inf


def _inset_wmax(prep):
    limits = []
    for rec in prep:
        if isinstance(rec, KernelError):
            return None
        _, face, points, normal, corners = rec
        n = len(points)
        dirs = [_div(mm, den) for mm, den in corners]
        _edge_limits(points, dirs, limits)
        a0 = _dot(_newell(points), normal) - EPS
        s1 = s2 = None
        for k in range(n):
            k1 = (k + 1) % n
            t1 = _add(_cross(points[k], dirs[k1]), _cross(dirs[k], points[k1]))
            t2 = _cross(dirs[k], dirs[k1])
            s1 = t1 if s1 is None else _add(s1, t1)
            s2 = t2 if s2 is None else _add(s2, t2)
        limits.append(_quad_first_root(a0, _dot(s1, normal), _dot(s2, normal)))
    return min(limits, default=math.inf) * (1 - _REL_MARGIN)


def _planar_all(loops, x, tol):
    for old, dd in loops:
        n = len(old)
        pts = [_add(old[k], _scale(x, dd[k])) for k in range(n)]
        normal = _newell(pts)
        length = math.sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
        safe = length if length >= EPS else 1.0
        mean = pts[0]
        for q in pts[1:]:
            mean = _add(mean, q)
        mean = _div(mean, float(n))
        u = _div(normal, safe)
        dev, nan = -math.inf, False
        for q in pts:
            d = abs(_dot(_sub(q, mean), u))
            nan |= d != d
            if d > dev:
                dev = d
        if not (length >= EPS) or nan or not (dev <= tol):
            return False
    return True


def _bevel_wmax(m, prep, tol, w_top, samples, steps=48, grid=64):
    limits, dirs, bent = [], {}, set()
    v = None
    for rec in prep:
        if isinstance(rec, KernelError):
            return None
        kind = rec[0]
        if kind == "vertex":
            v = rec[1]
            continue
        if kind == "corner":
            _, mm, den, faces = rec
            d = _div(mm, den)
        elif kind == "one":
            _, u, sine, half, faces = rec
            d = _div(u, sine)
            limits.append(half * sine)
        else:
            _, u, sine, checks, faces = rec
            d = _div(u, sine)
            for direction, half in checks:
                s = _dot(d, direction)
                if s > 0:
                    limits.append(half / s)
            bent.update(faces)
        for face in faces:
            dirs[face, v] = d
    zero = (0.0, 0.0, 0.0)
    loops = []
    for i, face in enumerate(m.f):
        if not any((i, x) in dirs for x in face):
            continue
        old = [m.v[x] for x in face]
        dd = [dirs.get((i, x), zero) for x in face]
        _edge_limits(old, dd, limits)
        if i in bent and len(face) > 3:
            loops.append((old, dd))
    w = min(limits, default=math.inf) * (1 - _REL_MARGIN)
    if not loops:
        return w
    top = min(w, w_top) if w_top is not None else w
    if not math.isfinite(top):
        return w
    points = sorted({top * k / grid for k in range(1, grid + 1)} | {x for x in samples if 0 < x <= top})
    first = next((i for i, x in enumerate(points) if not _planar_all(loops, x, tol)), len(points))
    if first < len(points):
        low, high = (points[first - 1] if first else 0.0), points[first]
        for _ in range(steps):
            mid = (low + high) / 2
            if _planar_all(loops, mid, tol):
                low = mid
            else:
                high = mid
        return low
    return w if top == w else top


def _op_wmax(m, kind, sel, arg, c, w_top, samples):
    try:
        if kind == 1:
            chosen = _sel_edges(m, sel, arg, c["cos"], c["weld"])
            return _bevel_wmax(m, _bevel_prep(m, chosen), c["tol"], w_top, samples)
        return _inset_wmax(_inset_prep(m, _sel_faces(m, sel, c["cos"])))
    except KernelError:
        return None


# ---------------------------------------------------------------- the arm

# Kernel-source handshake (advisor 15 Dec, Q3 (iii)): this arm mirrors the numpy kernel, so it refuses to run when
# the code it mirrors has changed since it was verified byte-identical: the files ops/mesh/selectors/width_fit, and
# in build.py the functions apply/_apply/_clamped, in native.py pack (read from the source files, not the live
# objects, which a harness may wrap). After any such change: re-run the equivalence (fingerprint --check, harness,
# pytest), then update MIRROR_SHA.
MIRROR_SHA = "4799d5b7a652f44686bea826fb248f13a82b617505ee30bb214fe432a3e26c6b"
_MIRROR_FILES = ("ops.py", "mesh.py", "selectors.py", "width_fit.py")
_MIRROR_FUNCS = (("build.py", ("apply", "_apply", "_clamped")), ("../native.py", ("pack",)))
_MIRROR_GOT = []


def mirror_hash():
    """sha256 over the numpy-kernel source this arm mirrors."""
    if not _MIRROR_GOT:
        import ast
        import hashlib
        from pathlib import Path
        here = Path(__file__).resolve().parent
        h = hashlib.sha256()
        for name in _MIRROR_FILES:
            h.update(name.encode() + b"\0" + (here / name).read_bytes() + b"\0")
        for name, funcs in _MIRROR_FUNCS:
            text = (here / name).read_text()
            defs = {n.name: n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}
            for f in funcs:
                h.update(f"{name}:{f}".encode() + b"\0" + ast.get_source_segment(text, defs[f]).encode() + b"\0")
        _MIRROR_GOT.append(h.hexdigest())
    return _MIRROR_GOT[0]


def provenance():
    """R11 fields for every run row that used the control arm."""
    import hashlib
    from pathlib import Path
    from .. import native
    return {"scalar_arm_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "scalar_mirror_hash": mirror_hash(), "scalar_mirror_ok": mirror_hash() == MIRROR_SHA,
            "numpy": np.__version__, "gelsd": bool(native._gelsd_address())}


class Arm:
    """Same interface and contract as polyzero.native.Arm, in pure Python (the 9(vi) control arm)."""
    name = "scalar"

    def __init__(self, cfg):
        if mirror_hash() != MIRROR_SHA:
            raise RuntimeError(f"scalar arm: the numpy kernel it mirrors changed (mirror hash {mirror_hash()} != "
                               f"{MIRROR_SHA}); re-run the equivalence, then update scalar_arm.MIRROR_SHA")
        self.c = {"weld": float(cfg["weld_distance_m"]), "tol": float(cfg["planar_tol_m"]),
                  "cos": float(cfg["selector_normal_cos"]), "max_res": float(cfg["extrude_max_residual"]),
                  "max_miter": float(cfg["extrude_max_miter"])}
        self.counts = Counter()

    def _rep(self, mesh):
        h = getattr(mesh, "_pzs", None)
        if h is not None and h[0] is mesh.verts and h[1] is mesh.faces and h[2] is mesh.seams:
            return h[3]
        verts = mesh.verts
        if not isinstance(verts, np.ndarray) or verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0:
            return None
        nv = len(verts)
        faces = mesh.faces
        if any(len(f) < 3 or min(f) < 0 or max(f) >= nv for f in faces):
            return None
        m = _M([tuple(p) for p in verts.astype(np.float64).tolist()], [list(f) for f in faces], set(mesh.seams))
        self.counts["handles_from_python"] += 1
        mesh._pzs = (mesh.verts, mesh.faces, mesh.seams, m)
        return m

    def _export(self, m):
        out = Mesh.__new__(Mesh)
        out.verts = np.array(m.v, dtype=np.float64).reshape(-1, 3)
        out.faces = [tuple(f) for f in m.f]
        out.seams = set(m.seams)
        out._pzs = (out.verts, out.faces, out.seams, m)
        return out

    def apply(self, mesh, op):
        from ..native import pack
        packed = pack(op)
        if packed is None or mesh is None:
            return None
        m = self._rep(mesh)
        if m is None:
            self.counts["apply_fallback:handle"] += 1
            return None
        try:
            out, noop = _apply(m, packed, self.c)
            out = _finalize(out, self.c["tol"], self.c["weld"])
        except _Fallback as e:
            self.counts[f"apply_fallback:{e}"] += 1
            return None
        except KernelError as e:
            self.counts["native_ops"] += 1
            if e.code == "no_cut":
                raise KernelError("no_cut", f"{op.params['axis']} {op.params['position']}") from None
            raise
        self.counts["native_ops"] += 1
        return self._export(out), noop

    def wmax(self, mesh, kind, selector, w_top=None, samples=()):
        """As polyzero.native.Arm.wmax: (handled, w or None)."""
        from ..native import wmax_sel
        code = wmax_sel(kind, selector)
        if code is None or mesh is None:
            return False, None
        m = self._rep(mesh)
        if m is None:
            self.counts["wmax_fallback:handle"] += 1
            return False, None
        self.counts["native_wmax"] += 1
        top = None if w_top is None else float(w_top)
        return True, _op_wmax(m, code[0], code[1], code[2], self.c, top, [float(x) for x in np.asarray(samples).reshape(-1)])

    def finalize(self, mesh, source=None):
        m = None
        h = getattr(source, "_pzs", None) if source is not None else None
        if h is not None and h[0] is source.verts and h[1] is source.faces and h[2] is source.seams \
                and len(mesh.verts) == len(source.verts) and mesh.faces == source.faces and mesh.seams == source.seams:
            m = _M([tuple(p) for p in np.asarray(mesh.verts, dtype=np.float64).tolist()], h[3].f, h[3].seams)
            mesh._pzs = (mesh.verts, mesh.faces, mesh.seams, m)
        if m is None:
            m = self._rep(mesh)
        if m is None:
            self.counts["finalize_fallback:handle"] += 1
            return None
        try:
            out = _finalize(m, self.c["tol"], self.c["weld"])
        except _Fallback as e:
            self.counts[f"finalize_fallback:{e}"] += 1
            return None
        self.counts["native_finalize"] += 1
        return self._export(out)


def raster_keys(px, py, pz, counts, zlow, zspan, res, eps, id_bits, levels_m1):
    """Control arm of native.raster_keys: the same loop in pure Python. Python floats are float64, so each step is
    rounded back to float32 through numpy.float32 scalars to keep torch's float32 arithmetic (slow by design: this is
    the arm Rust must beat by >= 2x)."""
    import numpy as np
    f = np.float32
    rows, n = px.shape[0], px.shape[1]
    zlow, zspan = np.asarray(zlow, np.float32).reshape(-1), np.asarray(zspan, np.float32).reshape(-1)
    out = np.full(rows * res * res, np.iinfo(np.int64).max, dtype=np.int64)
    eps, lm1, half, resm1 = f(eps), f(levels_m1), f(0.5), f(res - 1)
    PX, PY, PZ = px.tolist(), py.tolist(), pz.tolist()
    for r in range(rows):
        base, zl, zs = r * res * res, f(zlow[r]), f(zspan[r])
        for t in range(int(counts[r])):
            (xa, xb, xc), (ya, yb, yc), (za, zb, zc) = ([f(v) for v in A[r][t]] for A in (PX, PY, PZ))
            x0 = max(f(np.floor(min(xa, xb, xc) - half)), f(0))
            x1 = min(f(np.ceil(max(xa, xb, xc) - half)), resm1)
            y0 = max(f(np.floor(min(ya, yb, yc) - half)), f(0))
            y1 = min(f(np.ceil(max(ya, yb, yc) - half)), resm1)
            area = (xb - xa) * (yc - ya) - (xc - xa) * (yb - ya)
            if not (max(x1 - x0, y1 - y0) + f(1) > 0 and x1 >= x0 and y1 >= y0 and abs(area) >= eps):
                continue
            sign = f(1) if area > 0 else f(-1)
            d12x, d12y, d20x, d20y, d01x, d01y = xc - xb, yc - yb, xa - xc, ya - yc, xb - xa, yb - ya
            for gy in range(int(y0), int(y1) + 1):
                cy = f(gy) + half
                for gx in range(int(x0), int(x1) + 1):
                    cx = f(gx) + half
                    w0 = d12x * (cy - yb) - d12y * (cx - xb)
                    w1 = d20x * (cy - yc) - d20y * (cx - xc)
                    w2 = d01x * (cy - ya) - d01y * (cx - xa)
                    if not (w0 * sign >= 0 and w1 * sign >= 0 and w2 * sign >= 0):
                        continue
                    q = min(max((((w0 * za + w1 * zb + w2 * zc) / area) - zl) / zs, f(0)), f(1)) * lm1
                    key = (int(q) << id_bits) | t
                    at = base + gy * res + gx
                    if key < out[at]:
                        out[at] = key
    return out
