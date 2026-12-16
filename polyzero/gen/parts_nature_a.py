"""Helpers shared by the nature-A kinds (broadleaf_tree, palm_tree, dead_tree, rock_cluster, rock_arch, bush).

Limbs: a tapered cylinder from a base point along a direction, its base sunk inside the parent (the limb's side
crosses the parent's surface, so contact holds by construction).

Convex bodies (rocks, slabs, lobes): the prim's own kernel mesh (polyzero.kernel.prims.make) placed in the world,
with its face planes. `settle` moves a body along a direction until it sinks a set depth into another convex body
(penetration of the body's slightly shrunk vertices), so contact holds by construction and the overlap stays small
(no part buried, no part swallowed). `top_at` casts a vertical ray down onto a convex body.

Determinism: no set iteration; numpy only; randomness only from the Generator the kind passes in.
"""
import numpy as np

from .grammar import R, T, rigid
from ..kernel.mesh import newell
from ..kernel.prims import make

SHRINK = 0.9        # sample points of a body: its vertices pulled 10 % toward its centroid (inside it, convex)
IN_RADIUS = {1: 0.934, 2: 0.982}   # icosphere in-radius / circum-radius (kernel prims)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def aim(direction, spin=0.0):
    """4x4 rotation taking local +z to `direction` (Euler (0, tilt, azimuth)), after a spin about local z."""
    d = unit(direction)
    tilt = float(np.degrees(np.arccos(np.clip(d[2], -1.0, 1.0))))
    az = float(np.degrees(np.arctan2(d[1], d[0]))) if np.hypot(d[0], d[1]) > 1e-9 else 0.0
    return rigid((0.0, 0.0, 0.0), (0.0, tilt, az)) @ R(0, 0, spin)


def lean_dir(tilt_deg, az_deg):
    t, a = np.radians(tilt_deg), np.radians(az_deg)
    return np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)])


def tilt_of(direction):
    return float(np.degrees(np.arccos(np.clip(unit(direction)[2], -1.0, 1.0))))


def limb_pose(base, direction, sink, spin=0.0):
    """World pose of a cylinder/cone prim (origin bottom centre, along +z) whose axis starts `sink` behind `base`."""
    d = unit(direction)
    return T(*(np.asarray(base, float) - d * sink)) @ aim(d, spin)


def frame_point(pose, p):
    return (pose @ np.array([p[0], p[1], p[2], 1.0]))[:3]


def bend_about(direction, angle_deg, toward):
    """Rotate `direction` by angle toward the vector `toward` (in their common plane)."""
    d = unit(direction)
    t = np.asarray(toward, float) - d * float(np.dot(toward, d))
    if np.linalg.norm(t) < 1e-9:
        t = np.cross(d, [1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.cross(d, [0.0, 1.0, 0.0])
    t = unit(t)
    a = np.radians(angle_deg)
    return unit(np.cos(a) * d + np.sin(a) * t)


# ---------------------------------------------------------------- convex bodies

def centred_pose(centre, rot, height):
    """Pose of a prim (origin bottom centre, `height` tall) whose bounding-box centre lands on `centre`."""
    return T(*centre) @ rot @ T(0, 0, -height / 2)


class Convex:
    """A convex prim placed in the world: vertices, face planes (outward normals), centroid."""

    def __init__(self, prim, pose):
        mesh = make(prim)
        v = mesh.verts @ pose[:3, :3].T + pose[:3, 3]
        self.verts = v
        normals, offsets = [], []
        for f in mesh.faces:
            pts = v[list(f)]
            n = newell(pts)
            n = n / np.linalg.norm(n)
            normals.append(n)
            offsets.append(float(n @ pts[0]))
        self.normals, self.offsets = np.array(normals), np.array(offsets)
        self.centre = v.mean(axis=0)
        self.low, self.high = v.min(axis=0), v.max(axis=0)

    def depth(self, points):
        """Signed depth of points inside the body (> 0 inside, < 0 outside)."""
        p = np.atleast_2d(points)
        return (self.offsets[None, :] - p @ self.normals.T).min(axis=1)

    def samples(self):
        return self.centre + SHRINK * (self.verts - self.centre)

    def top_at(self, x, y):
        """Height where a vertical ray at (x, y) leaves the top of the body, or None if it misses."""
        up = self.normals[:, 2] > 1e-6
        down = self.normals[:, 2] < -1e-6
        flat = ~(up | down)
        xy = self.normals[:, 0] * x + self.normals[:, 1] * y
        if (xy[flat] > self.offsets[flat] + 1e-12).any():
            return None
        hi = ((self.offsets[up] - xy[up]) / self.normals[up, 2]).min()
        lo = ((self.offsets[down] - xy[down]) / self.normals[down, 2]).max() if down.any() else -np.inf
        return float(hi) if hi > lo else None


def penetration(a, b):
    """How deep body a's sample points reach into body b (max depth; < 0: apart)."""
    return float(b.depth(a.samples()).max())


def settle(prim, rot, height, start, direction, against, depth, reach, others=(), max_other=None, steps=40):
    """Centre of a body moved from `start` along `direction` (towards `against`) until its sample points reach
    `depth` into `against`. reach: the farthest travel tried. -> (centre, Convex) or None when it never reaches
    the depth or would cut more than `max_other` into one of `others` (other bodies already placed)."""
    d = unit(direction)
    start = np.asarray(start, float)

    def body(t):
        return Convex(prim, centred_pose(start + d * t, rot, height))

    def pen(t):
        return penetration(body(t), against)

    lo, hi = 0.0, float(reach)
    if pen(hi) < depth:
        return None
    if pen(lo) >= depth:   # already in at the start: back off along -d until just in
        back = 0.0
        step = float(reach) / 8
        for _ in range(64):
            back -= step
            if pen(back) < depth:
                lo, hi = back, back + step
                break
        else:
            return None
    for _ in range(steps):
        mid = (lo + hi) / 2
        if pen(mid) >= depth:
            hi = mid
        else:
            lo = mid
    c = body(hi)
    # neither body may swallow the other
    if (against.depth(c.verts) > 0).all() or (c.depth(against.verts) > 0).all():
        return None
    if max_other is not None:
        for o in others:
            if penetration(c, o) > max_other or penetration(o, c) > max_other:
                return None
    return start + d * hi, c


def random_rot(rng, tilt_max, yaw=True):
    """A random rock orientation: yaw (any), then tilts about x and y within +- tilt_max degrees."""
    rx, ry = rng.uniform(-tilt_max, tilt_max, 2)
    rz = rng.uniform(-180.0, 180.0) if yaw else 0.0
    return rigid((0.0, 0.0, 0.0), (float(rx), float(ry), float(rz)))


def max_tilt_deg(rot):
    """Largest elevation (degrees) of the local axes of a rotation that are not vertical-ish, for 'tilted'."""
    out = []
    for k in range(3):
        e = float(np.degrees(np.arcsin(min(1.0, abs(rot[2, k])))))
        out.append(e)
    return out


def is_tilted(rot, lo=10.5, hi=79.5):
    return any(lo <= e <= hi for e in max_tilt_deg(rot))


def body_low(prim, rot, height):
    """Lowest z of a body centred at the origin with this orientation."""
    return float(Convex(prim, centred_pose((0.0, 0.0, 0.0), rot, height)).low[2])


def size_of(prim):
    return prim["size"]



# ---------------------------------------------------------------- bodies with details (rocks, slabs, lobes)

_DETAIL_DEFAULTS = {"bevel": {"segments": 1}, "extrude": {"inset": 0.0, "mode": "region"}}
_CFG_CACHE = []


def _cfg():
    if not _CFG_CACHE:
        from ..config import load_config
        _CFG_CACHE.append(load_config())
    return _CFG_CACHE[0]


def detailed_mesh(prim, details=()):
    """The prim's kernel mesh with detail ops applied (pre-pose, the part's own space), as the kernel builds it."""
    from ..ir.schema import Op
    from ..kernel.build import apply
    cfg = _cfg()
    mesh = make(prim)
    for kind, params in details:
        full = dict(_DETAIL_DEFAULTS.get(kind, {}))
        full.update(params)
        mesh = apply(mesh, Op(kind, full), cfg)
    return mesh


class _Mesh:
    def __init__(self, verts, faces):
        self.verts, self.faces = verts, faces


class Shape:
    """A convex pre-pose mesh (prim + details; bevelled / tapered boxes stay convex) with its face planes;
    `at(pose)` places it in the world (vectorised: no per-face work per pose)."""

    def __init__(self, prim, details=()):
        self.prim, self.details = prim, list(details)
        raw = detailed_mesh(prim, details)
        # the kernel's bevel keeps the original box corners in the vertex array, used by no face: drop them, or
        # they pose as surface points (support points, depths) standing proud of the real body
        used = np.unique(np.concatenate([np.asarray(f, int) for f in raw.faces]))
        remap = np.full(len(raw.verts), -1, int)
        remap[used] = np.arange(len(used))
        mesh = _Mesh(raw.verts[used], [tuple(int(remap[i]) for i in f) for f in raw.faces])
        self.mesh = mesh
        self.height = float(prim["size"][2])
        normals, offsets = [], []
        for f in mesh.faces:
            pts = mesh.verts[list(f)]
            n = newell(pts)
            ln = float(np.linalg.norm(n))
            if ln < 1e-12:
                continue
            n = n / ln
            normals.append(n)
            # supporting plane through the farthest used vertex (faces of detailed meshes need not be planar:
            # a convex superset of the body)
            offsets.append(float((mesh.verts @ n).max()))
        self.normals, self.offsets = np.array(normals), np.array(offsets)
        # surface samples: vertices, face centroids and edge midpoints (sparse low-poly spheres need more than
        # their vertices for the depth measure to follow the surface)
        cents = [mesh.verts[list(f)].mean(axis=0) for f in mesh.faces]
        mids = [(mesh.verts[f[k]] + mesh.verts[f[(k + 1) % len(f)]]) / 2 for f in mesh.faces for k in range(len(f))]
        self.surface = np.vstack([mesh.verts, np.array(cents), np.array(mids)])

    def at(self, pose):
        return Placed(self, pose)

    def centred(self, centre, rot):
        return Placed(self, centred_pose(centre, rot, self.height))


class Placed(Convex):
    def __init__(self, shape, pose):
        rot, t = pose[:3, :3], pose[:3, 3]
        self.pose = pose
        self.verts = shape.mesh.verts @ rot.T + t
        self.normals = shape.normals @ rot.T
        self.offsets = shape.offsets + self.normals @ t
        self.centre = self.verts.mean(axis=0)
        self.low, self.high = self.verts.min(axis=0), self.verts.max(axis=0)
        self.faces = shape.mesh.faces
        self.surface = shape.surface @ rot.T + t

    def samples(self):
        return self.centre + SHRINK * (self.surface - self.centre)

    def soup(self):
        index = np.array([(f[0], f[k], f[k + 1]) for f in self.faces for k in range(1, len(f) - 1)])
        return self.verts[index]


def touches(a, b, margin=1.0):
    """The Judge's own touch test on two placed bodies' surfaces (within `margin` x the weld distance)."""
    from ..judge.checks import _touch
    return bool(_touch(a.soup(), b.soup(), margin * _cfg()["weld_distance_m"]))


def swallowed(a, b):
    """True when one body has every vertex inside the other."""
    return bool((b.depth(a.verts) > 0).all() or (a.depth(b.verts) > 0).all())


def slide(shape, rot, start, direction, against, depth, reach, others=(), max_other=None, steps=34):
    """Centre of `shape` (rotation `rot`) moved from `start` along `direction` until its sample points reach
    `depth` into `against` (a Placed body). -> (centre, Placed) or None: never reaches within `reach`, already
    in at the start, swallows or is swallowed, or cuts more than `max_other` into one of `others`."""
    d = unit(direction)
    start = np.asarray(start, float)

    def pen(t):
        return penetration(shape.centred(start + d * t, rot), against)

    march = 40
    ts = [float(reach) * k / march for k in range(march + 1)]
    ps = [pen(t) for t in ts]
    if ps[0] >= depth:
        return None
    for _ in range(4):      # deeper until the real surfaces touch (the planes are a convex superset)
        # the first crossing along the path (penetration need not grow monotonically: tilted bodies)
        k = next((k for k in range(1, march + 1) if ps[k] >= depth), None)
        if k is None:
            return None
        lo, hi = ts[k - 1], ts[k]
        for _ in range(steps):
            mid = (lo + hi) / 2
            if pen(mid) >= depth:
                hi = mid
            else:
                lo = mid
        c = shape.centred(start + d * hi, rot)
        if touches(c, against, 0.5):
            break
        depth *= 1.6
    else:
        return None
    if swallowed(c, against):
        return None
    if max_other is not None:
        for o in others:
            if penetration(c, o) > max_other or penetration(o, c) > max_other:
                return None
    return start + d * hi, c


def rest_on(shape, rot_of, p0, supports, lo, hi, sink, iters=40):
    """Rest a slab-like `shape` on two placed bodies at once: find the tilt t in [lo, hi] (rot_of(t) -> 4x4) at
    which its bottom plane (normal = its local +z) is a supporting plane of both bodies' highest points, then
    sink it `sink` into them (deeper until the Judge's touch test sees both contacts). The slab's centre lies on
    the vertical through `p0`. -> (t, centre, Placed) or None (no tilt in range rests on both)."""
    a, b = supports

    def gap(t):
        u = rot_of(t)[:3, 2]
        return float((a.verts @ u).max() - (b.verts @ u).max())

    g_lo, g_hi = gap(lo), gap(hi)
    if g_lo * g_hi > 0:
        return None
    for _ in range(iters):
        mid = (lo + hi) / 2
        g = gap(mid)
        if (g > 0) == (g_lo > 0):
            lo, g_lo = mid, g
        else:
            hi = mid
    t = (lo + hi) / 2
    rot = rot_of(t)
    u = rot[:3, 2]
    c = max(float((a.verts @ u).max()), float((b.verts @ u).max()))
    bottom = shape.height / 2 - float(shape.mesh.verts[:, 2].min())
    p0 = np.asarray(p0, float)
    for _ in range(4):
        centre = p0 + np.array([0.0, 0.0, (c + bottom - sink - float(u @ p0)) / float(u[2])])
        body = shape.centred(centre, rot)
        if touches(body, a, 0.5) and touches(body, b, 0.5):
            return t, centre, body
        sink *= 1.6
    return None
