"""D52 O2 control arm (9(vi)): a pure-Python scalar rewrite of the functions the native prototype ports, with the
same arithmetic as native/src/*.rs (plain float ops in the reference's order; math.atan2 / math.sqrt). It exists to
decide whether Rust earns its place: Rust is kept only if it beats THIS by >= 2x (D29). Search harness only, like
polyzero.native; the numpy kernel stays the reference.
"""
import math

from .mesh import EPS, KernelError, Mesh

_DEG = 180.0 / math.pi


def _newell(pts):
    n = len(pts)
    sx = sy = sz = 0.0
    for k in range(n):
        ax, ay, az = pts[k]
        bx, by, bz = pts[(k + 1) % n]
        cx, cy, cz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
        if k == 0:
            sx, sy, sz = cx, cy, cz
        else:
            sx, sy, sz = sx + cx, sy + cy, sz + cz
    return sx, sy, sz


def _angles(pts, nx, ny, nz):
    n = len(pts)
    out = []
    for k in range(n):
        px, py, pz = pts[k]
        qx, qy, qz = pts[(k + 1) % n]
        rx, ry, rz = pts[k - 1]
        ax, ay, az = qx - px, qy - py, qz - pz
        bx, by, bz = rx - px, ry - py, rz - pz
        cx, cy, cz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
        ang = math.atan2(math.sqrt(cx * cx + cy * cy + cz * cz), ax * bx + ay * by + az * bz) * _DEG
        out.append(360.0 - ang if cx * nx + cy * ny + cz * nz < -EPS else ang)
    return out


def _flat_convex(pts, tol):
    x, y, z = _newell(pts)
    length = math.sqrt(x * x + y * y + z * z)
    if length < EPS:
        return False
    nx, ny, nz = x / length, y / length, z / length
    if len(pts) == 3:
        return True
    k = len(pts)
    mx, my, mz = pts[0]
    for p in pts[1:]:
        mx, my, mz = mx + p[0], my + p[1], mz + p[2]
    mx, my, mz = mx / k, my / k, mz / k
    dev = max(abs((p[0] - mx) * nx + (p[1] - my) * ny + (p[2] - mz) * nz) for p in pts)
    if dev > tol:
        return False
    return max(_angles(pts, nx, ny, nz)) < 180 - 1e-6


def _fan(pts):
    n = len(pts)
    nx, ny, nz = _newell(pts)
    best, best_score = None, -1.0
    for apex in range(n):
        score = 360.0
        for i in range(1, n - 1):
            tri = (pts[apex], pts[(apex + i) % n], pts[(apex + i + 1) % n])
            tx, ty, tz = _newell(tri)
            if tx * nx + ty * ny + tz * nz <= EPS:
                score = -1.0
                break
            score = min(score, min(_angles(tri, nx, ny, nz)))
        if score > best_score + 1e-9:
            best, best_score = apex, score
    return best


def finalize_check(mesh, cfg):
    """Same contract as polyzero.native.finalize_check: Mesh.finalize + the coincident-faces check."""
    tol, weld = cfg["planar_tol_m"], cfg["weld_distance_m"]
    V = mesh.verts.tolist()
    faces = []
    for face in mesh.faces:
        if len(set(face)) != len(face) or len(face) < 3:
            raise KernelError("degenerate", "face repeats a vertex")
        pts = [V[i] for i in face]
        if len(face) == 3 or _flat_convex(pts, tol):
            faces.append(face)
            continue
        apex = _fan(pts)
        if apex is None:
            raise KernelError("concave_face")
        n = len(face)
        faces += [(face[apex], face[(apex + i) % n], face[(apex + i + 1) % n]) for i in range(1, n - 1)]
    used = sorted({i for f in faces for i in f})
    new = {old: i for i, old in enumerate(used)}
    out = Mesh.__new__(Mesh)
    out.verts = mesh.verts[used]
    out.faces = [tuple(new[i] for i in f) for f in faces]
    edges = set()
    for f in out.faces:
        for j in range(len(f)):
            a, b = f[j], f[(j + 1) % len(f)]
            edges.add((a, b) if a < b else (b, a))
    seams = set()
    for a, b in mesh.seams:
        if a in new and b in new:
            na, nb = new[a], new[b]
            e = (na, nb) if na < nb else (nb, na)
            if e in edges:
                seams.add(e)
    out.seams = seams
    grid = [(round(x / weld), round(y / weld), round(z / weld)) for x, y, z in (V[i] for i in used)]
    keys = {tuple(sorted(grid[i] for i in f)) for f in out.faces}
    if len(keys) != len(out.faces):
        raise KernelError("coincident_faces")
    return out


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
