"""Helpers shared by the medieval_fantasy wave-A kinds (wooden_cart, weapon_rack, shield, candelabra, cauldron,
throne). Built on grammar.py only; no set iteration, no randomness of their own (every draw comes from the
kind's numpy Generator).
"""
import numpy as np

from ..kernel import prims
from .grammar import jitter_colour

FULL = {"cyl": {"segments": 8}, "cone": {"segments": 8}, "uvsphere": {"segments": 8},
        "torus": {"segments": 8, "minor_segments": 4, "thickness": 0.25}, "icosphere": {"subdiv": 1}}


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


def torus_radii(prim):
    """(inner, centre, outer) radii at the ring's VERTICES in the torus plane, and the flat factor cos(pi/n):
    at a flat (between two vertices) every radius is that much smaller."""
    v = prim_verts(prim)
    rad = np.linalg.norm(v[:, :2], axis=1)
    inner, outer = float(rad.min()), float(rad.max())
    return inner, 0.5 * (inner + outer), outer, float(np.cos(np.pi / full_prim(prim)["segments"]))


def cuts(axis, m, lo=0.0, hi=1.0):
    """m loopcuts spread evenly over (lo, hi) of the part's extent along `axis`."""
    return [("loopcut", {"axis": axis, "position": round(lo + (hi - lo) * (k + 1) / (m + 1), 4)})
            for k in range(m)]


def fit(width, extent, f):
    """A bevel/inset width that leaves at least 1.5 f of face across `extent`, or None (skip the detail)."""
    return round(width, 4) if extent - 2 * width >= 1.5 * f else None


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


def lowest(prim, m):
    """Lowest world z of a prim placed by the 4x4 `m`."""
    return float(prim_verts(prim, m)[:, 2].min())


def ray_z(prim, m, x, y):
    """(lowest, highest) z where the vertical line through (x, y) meets the placed prim's surface, or None.
    Kernel geometry (flats and facets exact), so a sink computed from it is a real sink."""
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


def torus_thickness(k):
    """Torus `thickness` param whose square tube (minor_segments 4) has inner/outer flat ratio k (0 < k < 1)."""
    r = 0.5 * (1 - k) / (1.707107 - 0.292893 * k)
    return float(round(2 * r, 4))


def rz(deg):
    """4x4 rotation about z (degrees)."""
    a = np.radians(deg)
    m = np.eye(4)
    m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return m


def ball_res(d, s, r, f):
    """(segments, rings) for a uv sphere of diameter d, lowered from (s, r) until the shortest edge (at the poles)
    is at least 0.4 f (f = feature_floor = 3x the Judge's sliver size)."""
    while d * np.sin(np.pi / r) * np.sin(np.pi / s) < 0.4 * f and (s > 8 or r > 4):
        if r > 4:
            r -= 2
        else:
            s -= 4
    return int(s), int(r)
