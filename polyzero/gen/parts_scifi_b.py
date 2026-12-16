"""Helpers shared by the scifi_vehicles wave-B kinds (quad_drone, defense_turret, satellite, hover_tank,
utility_robot, lunar_lander). Built on grammar.py only; no set/frozenset usage, no randomness of their own.
"""
import numpy as np

from ..kernel import prims
from .grammar import R, T, jitter_colour, rigid

FULL = {
    "cyl": {"segments": 8},
    "cone": {"segments": 8},
    "uvsphere": {"segments": 8},
    "torus": {"segments": 8, "minor_segments": 4, "thickness": 0.25},
    "icosphere": {"subdiv": 1},
}


def full_prim(prim):
    """Prim params with config defaults filled in for kernel.prims.make."""
    out = dict(FULL.get(prim["type"], {}))
    out.update(prim)
    if out["type"] == "uvsphere" and "rings" not in out:
        out["rings"] = max(3, out["segments"] // 2)
    return out


def prim_verts(prim, m=None):
    """World vertices of a prim placed by 4x4 matrix m."""
    v = prims.make(full_prim(prim)).verts
    if m is None:
        return v
    return v @ m[:3, :3].T + m[:3, 3]


def lowest(prim, m):
    """Lowest world z of a prim placed by 4x4 matrix m."""
    return float(prim_verts(prim, m)[:, 2].min())


def highest(prim, m):
    """Highest world z of a prim placed by 4x4 matrix m."""
    return float(prim_verts(prim, m)[:, 2].max())


def torus_radii(prim):
    """(inner, centre, outer, flat_factor) radii of a torus prim in its XY plane."""
    v = prim_verts(prim)
    rad = np.linalg.norm(v[:, :2], axis=1)
    inner, outer = float(rad.min()), float(rad.max())
    return inner, 0.5 * (inner + outer), outer, float(np.cos(np.pi / full_prim(prim)["segments"]))


def torus_thickness(k):
    """Torus thickness param whose minor_segments=4 square tube has inner / outer flat ratio k."""
    r = 0.5 * (1.0 - k) / (1.707107 - 0.292893 * k)
    return float(round(2.0 * r, 4))


def cuts(axis, m, lo=0.08, hi=0.92):
    """m loopcuts spread evenly over (lo, hi) of the part's extent along axis."""
    if m <= 0:
        return []
    return [("loopcut", {"axis": axis, "position": round(lo + (hi - lo) * (k + 1) / (m + 1), 4)})
            for k in range(m)]


def fit(width, extent, f):
    """Bevel / inset width leaving >= 1.5 * f of face across extent, or None."""
    return round(float(width), 4) if extent - 2.0 * width >= 1.5 * f and width >= 0.8 * f else None


def bevel_op(edges, width, extent, f, segments=1):
    """Return [('bevel', ...)] when safe against sliver gate, else []."""
    w = fit(width, extent, f)
    return [("bevel", {"edges": edges, "width": w, "segments": segments})] if w else []


def apart(value, others, gap):
    """Shift value away from every value in others by at least gap (avoids coplanar flush faces)."""
    out = float(value)
    for _ in range(len(others) + 1):
        bad = [o for o in others if abs(out - o) < gap]
        if not bad:
            return out
        out = max(bad) + gap
    return out


def palette(rng, base, preset, amount=0.12):
    """Jittered flat colours (plain keeps base unchanged), preserving dict order."""
    return {k: jitter_colour(rng, v, 0.0 if preset == "plain" else amount) for k, v in base.items()}


def distinct(colours, used):
    """Number of distinct colours among the used keys (no sets)."""
    return len(dict.fromkeys(colours[k] for k in used))


def ensure_palette(colours, used, fallbacks, min_colours=3, max_colours=6):
    """Merge extras down to <= max_colours and bump up to >= min_colours distinct colours."""
    for merge_key, into_key in fallbacks:
        if distinct(colours, used) <= max_colours:
            break
        if merge_key in colours and into_key in colours:
            colours[merge_key] = colours[into_key]
    if distinct(colours, used) < min_colours:
        pool = ("#2B2D42", "#D9A441", "#5DADE2", "#C0392B", "#E8E8EC", "#52606D")
        used_vals = [colours[k] for k in used]
        for k in used:
            if distinct(colours, used) >= min_colours:
                break
            if used_vals.count(colours[k]) > 1:
                for cand in pool:
                    if cand not in [colours[u] for u in used]:
                        colours[k] = cand
                        break
                used_vals = [colours[u] for u in used]
    return colours


def unique_colour(colours, key, used, base_hex):
    """Ensure colours[key] differs from all other used colours (for small-colour parts)."""
    others = [colours[k] for k in used if k != key]
    if colours[key] in others:
        colours[key] = base_hex.upper()
    k = 0
    while colours[key] in others and k < 8:
        c = int(colours[key][1:], 16) ^ (0x101010 * (k + 1))
        colours[key] = f"#{c:06X}"
        k += 1
    return colours


def unit(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


def aim(direction, spin=0.0):
    """4x4 rotation taking local +z to direction after spin about local z."""
    d = unit(direction)
    tilt = float(np.degrees(np.arccos(np.clip(d[2], -1.0, 1.0))))
    az = float(np.degrees(np.arctan2(d[1], d[0]))) if np.hypot(d[0], d[1]) > 1e-9 else 0.0
    return rigid((0.0, 0.0, 0.0), (0.0, tilt, az)) @ R(0, 0, spin)


def strut_between(p0, p1, radius_or_w, sink=0.0):
    """(length, world_matrix) for a prim along +z spanning from p0 to p1, extended by sink at both ends."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    vec = p1 - p0
    dist = float(np.linalg.norm(vec))
    d = unit(vec)
    length = dist + 2.0 * sink
    pose = T(*(p0 - d * sink)) @ aim(d)
    return length, pose


def rz(deg):
    """4x4 rotation about z (degrees)."""
    a = np.radians(deg)
    m = np.eye(4)
    m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return m


def ball_res(d, s, r, f):
    """Clamp (segments, rings) for a uvsphere of min extent d so pole edges stay >= 0.8 * f."""
    while d * np.sin(np.pi / r) * np.sin(np.pi / s) < 0.8 * f and (s > 8 or r > 4):
        if r > 4:
            r -= 2
        else:
            s -= 4
    return int(s), int(r)
