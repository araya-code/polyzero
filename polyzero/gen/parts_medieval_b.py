"""Helpers shared by the medieval_fantasy wave-B kinds (banner_stand, potion_bottle, bookshelf, catapult,
crystal_cluster, hourglass). Built on grammar.py only; no set iteration, no randomness of their own
(every draw comes from the kind's numpy Generator).
"""
import numpy as np

from ..kernel import prims
from ..kernel.mesh import newell
from .grammar import PartSpec, R, T, jitter_colour, rigid

FULL = {
    "cyl": {"segments": 8},
    "cone": {"segments": 8},
    "uvsphere": {"segments": 8},
    "torus": {"segments": 8, "minor_segments": 4, "thickness": 0.25},
    "icosphere": {"subdiv": 1},
}


def full_prim(prim):
    """The prim's params with the config defaults filled in (what kernel.prims.make needs)."""
    out = dict(FULL.get(prim["type"], {}))
    out.update(prim)
    if out["type"] == "uvsphere" and "rings" not in out:
        out["rings"] = max(3, out["segments"] // 2)
    return out


def prim_verts(prim, m=None):
    """World vertices of a prim placed by the 4x4 `m` (kernel geometry, so radii and flats are exact)."""
    v = prims.make(full_prim(prim)).verts
    if m is None:
        return v
    return v @ m[:3, :3].T + m[:3, 3]


def lowest(prim, m):
    """Lowest world z of a prim placed by the 4x4 `m`."""
    return float(prim_verts(prim, m)[:, 2].min())


def highest(prim, m):
    """Highest world z of a prim placed by the 4x4 `m`."""
    return float(prim_verts(prim, m)[:, 2].max())


def torus_radii(prim):
    """(inner, centre, outer) radii at the ring's VERTICES in the torus plane, and the flat factor cos(pi/n)."""
    v = prim_verts(prim)
    rad = np.linalg.norm(v[:, :2], axis=1)
    inner, outer = float(rad.min()), float(rad.max())
    return inner, 0.5 * (inner + outer), outer, float(np.cos(np.pi / full_prim(prim)["segments"]))


def torus_thickness(k):
    """Torus `thickness` param whose square tube (minor_segments 4) has inner/outer flat ratio k (0 < k < 1)."""
    r = 0.5 * (1.0 - k) / (1.707107 - 0.292893 * k)
    return float(round(2.0 * r, 4))


def cuts(axis, m, lo=0.0, hi=1.0):
    """m loopcuts spread evenly over (lo, hi) of the part's extent along `axis`."""
    return [("loopcut", {"axis": axis, "position": round(lo + (hi - lo) * (k + 1) / (m + 1), 4)})
            for k in range(m)]


def fit(width, extent, f):
    """A bevel/inset width that leaves at least 1.5 f of face across `extent`, or None (skip the detail)."""
    return round(width, 4) if extent - 2.0 * width >= 1.5 * f else None


def apart(value, others, gap):
    """`value` moved up until it differs from every value in `others` by at least `gap` (flush rule)."""
    out = value
    for _ in range(len(others) + 1):
        bad = [o for o in others if abs(out - o) < gap]
        if not bad:
            return out
        out = max(bad) + gap
    return out


def palette(rng, base, preset, amount=0.12):
    """Jittered flat colours (plain: the base colours unchanged), in the base dict's order."""
    return {k: jitter_colour(rng, v, 0.0 if preset == "plain" else amount) for k, v in base.items()}


def distinct(colours, used):
    """Number of distinct colours among the used keys."""
    return len(dict.fromkeys(colours[k] for k in used))


def unique_colour(colours, key, used, base_hex):
    """Make colours[key] differ from every other used colour (a small-colour part keeps its own colour)."""
    others = [colours[k] for k in used if k != key]
    if colours[key] in others:
        colours[key] = base_hex.upper()
    k = 0
    while colours[key] in others and k < 8:
        c = int(colours[key][1:], 16) ^ (0x101010 * (k + 1))
        colours[key] = f"#{c:06X}"
        k += 1
    return colours


def rz(deg):
    """4x4 rotation about z (degrees)."""
    a = np.radians(deg)
    m = np.eye(4)
    m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return m


def unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


def aim(direction, spin=0.0):
    """4x4 rotation taking local +z to `direction` (Euler (0, tilt, azimuth)), after a spin about local z."""
    d = unit(direction)
    tilt = float(np.degrees(np.arccos(np.clip(d[2], -1.0, 1.0))))
    az = float(np.degrees(np.arctan2(d[1], d[0]))) if np.hypot(d[0], d[1]) > 1e-9 else 0.0
    return rigid((0.0, 0.0, 0.0), (0.0, tilt, az)) @ R(0, 0, spin)


def ball_res(d, s, r, f):
    """(segments, rings) for a uv sphere of diameter d, lowered from (s, r) until the shortest edge (at the poles)
    is at least 0.4 f (f = feature_floor = 3x the Judge's sliver size)."""
    while d * np.sin(np.pi / r) * np.sin(np.pi / s) < 0.4 * f and (s > 8 or r > 4):
        if r > 4:
            r -= 2
        else:
            s -= 4
    return int(s), int(r)


def ray_z(prim, m, x, y):
    """(lowest, highest) z where the vertical line through (x, y) meets the placed prim's surface, or None."""
    mesh = prims.make(full_prim(prim))
    v = mesh.verts @ m[:3, :3].T + m[:3, 3]
    hits = []
    for f in mesh.faces:
        for k in range(1, len(f) - 1):
            a, b, c = v[f[0]], v[f[k]], v[f[k + 1]]
            d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if abs(d) < 1e-12:
                continue
            u = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / d
            w = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / d
            if u >= -1e-9 and w >= -1e-9 and u + w <= 1 + 1e-9:
                hits.append(float(a[2] + u * (b[2] - a[2]) + w * (c[2] - a[2])))
    if not hits:
        return None
    return min(hits), max(hits)


class Convex:
    """A convex prim placed in the world: vertices, face planes (outward normals), centroid."""

    def __init__(self, prim, pose):
        mesh = prims.make(full_prim(prim))
        v = mesh.verts @ pose[:3, :3].T + pose[:3, 3]
        self.verts = v
        normals, offsets = [], []
        for f in mesh.faces:
            pts = v[list(f)]
            n = newell(pts)
            n = n / np.linalg.norm(n)
            normals.append(n)
            offsets.append(float(n @ pts[0]))
        self.normals = np.array(normals)
        self.offsets = np.array(offsets)
        self.centre = v.mean(axis=0)
        self.low, self.high = v.min(axis=0), v.max(axis=0)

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


def linear_array_part(name, role, parent, colour, prim, attach, pre, count, offset, world=None, details=None):
    """Linear array of `count` copies; count == 1 becomes a plain posed part (no pre without an array)."""
    details = [] if details is None else list(details)
    if count > 1:
        return PartSpec(
            name, role, parent, colour, prim, attach=attach, pre=pre, details=details,
            arrays=[{"mode": "linear", "count": count, "offset": [round(float(v), 4) for v in offset]}],
            world=np.eye(4) if world is None else world,
        )
    pose = pre if world is None else (world @ pre)
    return PartSpec(name, role, parent, colour, prim, attach=attach, details=details, world=pose)
