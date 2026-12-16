"""Shared geometry and placement helpers for the nature-B kinds
(mushroom_cluster, cactus, tree_stump, flower_plant, grass_tuft, branching_coral).

Determinism: no set iteration or set literals; numpy only; randomness only from the Generator passed in.
"""
import numpy as np

from .grammar import R, T, rigid, snap
from ..kernel.mesh import newell
from ..kernel.prims import make

SHRINK = 0.9
_DETAIL_DEFAULTS = {"bevel": {"segments": 1}, "extrude": {"inset": 0.0, "mode": "region"}}
_CFG_CACHE = []


def _cfg():
    if not _CFG_CACHE:
        from ..config import load_config
        _CFG_CACHE.append(load_config())
    return _CFG_CACHE[0]


def unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


def aim(direction, spin=0.0):
    """4x4 rotation taking local +z to `direction` after a spin about local z."""
    d = unit(direction)
    tilt = float(np.degrees(np.arccos(np.clip(d[2], -1.0, 1.0))))
    az = float(np.degrees(np.arctan2(d[1], d[0]))) if np.hypot(d[0], d[1]) > 1e-9 else 0.0
    return rigid((0.0, 0.0, 0.0), (0.0, tilt, az)) @ R(0, 0, spin)


def lean_dir(tilt_deg, az_deg):
    t, a = np.radians(tilt_deg), np.radians(az_deg)
    return np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)])


def limb_pose(base, direction, sink, spin=0.0):
    """World pose of a prim (origin bottom centre, along +z) whose axis starts `sink` behind `base`."""
    d = unit(direction)
    return T(*(np.asarray(base, float) - d * sink)) @ aim(d, spin)


def perp_frame(direction):
    """Orthonormal pair (e1, e2) perpendicular to `direction`, with e1 biased upward."""
    d = unit(direction)
    up = np.array([0.0, 0.0, 1.0])
    e1 = up - d * float(up @ d)
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(d, [1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.cross(d, [0.0, 1.0, 0.0])
    e1 = unit(e1)
    e2 = unit(np.cross(d, e1))
    return e1, e2


def bend_about(direction, angle_deg, toward):
    """Rotate `direction` by `angle_deg` toward `toward` in their common plane."""
    d = unit(direction)
    t = np.asarray(toward, float) - d * float(np.dot(toward, d))
    if np.linalg.norm(t) < 1e-9:
        t = np.cross(d, [1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.cross(d, [0.0, 1.0, 0.0])
    t = unit(t)
    a = np.radians(angle_deg)
    return unit(np.cos(a) * d + np.sin(a) * t)


def dmin(seg, feat, mult=2.8):
    """Minimum diameter of a cyl / cone with `seg` segments so ring edges stay safely above `feat`."""
    return mult * feat / float(np.sin(np.pi / seg))


def loopcuts(n, lo=0.0, hi=1.0, axis="z"):
    """`n` evenly spaced loopcuts inside `(lo, hi)` along `axis`."""
    return [("loopcut", {"axis": axis, "position": round(lo + (hi - lo) * (j + 1) / (n + 1), 4)})
            for j in range(n)]


def detailed_mesh(prim, details=()):
    from ..ir.schema import Op
    from ..kernel.build import apply
    cfg = _cfg()
    mesh = make(prim)
    for kind, params in details:
        full = dict(_DETAIL_DEFAULTS.get(kind, {}))
        full.update(params)
        mesh = apply(mesh, Op(kind, full), cfg)
    return mesh


def centred_pose(centre, rot, height):
    return T(*centre) @ rot @ T(0, 0, -height / 2)


class _Mesh:
    def __init__(self, verts, faces):
        self.verts, self.faces = verts, faces


class Shape:
    """Pre-pose mesh (prim + details) with supporting planes and dense surface samples."""

    def __init__(self, prim, details=()):
        self.prim, self.details = prim, list(details)
        raw = detailed_mesh(prim, details)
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
            offsets.append(float((mesh.verts @ n).max()))
        self.normals, self.offsets = np.array(normals), np.array(offsets)
        cents = [mesh.verts[list(f)].mean(axis=0) for f in mesh.faces]
        mids = [(mesh.verts[f[k]] + mesh.verts[f[(k + 1) % len(f)]]) / 2 for f in mesh.faces for k in range(len(f))]
        self.surface = np.vstack([mesh.verts, np.array(cents), np.array(mids)])

    def at(self, pose):
        return Placed(self, pose)

    def centred(self, centre, rot):
        return Placed(self, centred_pose(centre, rot, self.height))


class Placed:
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

    def depth(self, points):
        p = np.atleast_2d(points)
        return (self.offsets[None, :] - p @ self.normals.T).min(axis=1)

    def samples(self):
        return self.centre + SHRINK * (self.surface - self.centre)

    def soup(self):
        index = np.array([(f[0], f[k], f[k + 1]) for f in self.faces for k in range(1, len(f) - 1)])
        return self.verts[index]


def penetration(a, b):
    return float(b.depth(a.samples()).max())


def touches(a, b, margin=1.0):
    from ..judge.checks import _touch
    return bool(_touch(a.soup(), b.soup(), margin * _cfg()["weld_distance_m"]))


def swallowed(a, b):
    return bool((b.depth(a.verts) > 0).all() or (a.depth(b.verts) > 0).all())


def slide(shape, rot, start, direction, against, depth, reach, others=(), max_other=None, steps=34):
    """Slide `shape` from `start` along `direction` until it reaches `depth` into `against`."""
    d = unit(direction)
    start = np.asarray(start, float)

    def pen(t):
        return penetration(shape.centred(start + d * t, rot), against)

    march = 40
    ts = [float(reach) * k / march for k in range(march + 1)]
    ps = [pen(t) for t in ts]
    if ps[0] >= depth:
        return None
    for _ in range(4):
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


def ensure_min_colours(bp, fallback_keys):
    """Ensure at least 3 distinct hex colours are used across `bp.parts`."""
    used = list(dict.fromkeys(bp.colours[q.colour].upper() for q in bp.parts))
    if len(used) >= 3:
        return
    hexes = [bp.colours[q.colour].upper() for q in bp.parts]
    for q in reversed(bp.parts):
        if len(used) >= 3:
            break
        if q.parent is not None and hexes.count(bp.colours[q.colour].upper()) > 1:
            for k in fallback_keys:
                hx = bp.colours[k].upper()
                if hx not in used:
                    q.colour = k
                    used.append(hx)
                    break
