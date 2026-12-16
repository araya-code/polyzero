"""Helpers shared by the buildings_structures wave-B kinds (gazebo, stone_gateway, camp_tent,
castle_wall_segment, utility_pole, oil_derrick).

Built on grammar.py only. No set iteration, no global randomness.
"""
import numpy as np

from ..ir.schema import IRError
from ..kernel.mesh import KernelError
from .grammar import GenError, R, T, fit_budget, jitter_colour, rigid, snap

ROBUST_ERRORS = (GenError, IRError, KernelError)


def cuts(axis, m, lo=0.0, hi=1.0):
    """m loopcuts spread evenly over (lo, hi) of the part's extent along `axis`."""
    return [("loopcut", {"axis": axis, "position": round(lo + (hi - lo) * (k + 1) / (m + 1), 4)})
            for k in range(m)]


def fit(width, extent, f):
    """A bevel/inset width that leaves at least 1.5 f of face across `extent`, or None (skip)."""
    return round(float(width), 4) if extent - 2 * width >= 1.5 * f else None


def bevel_op(width, extent, f, edges="all", segments=1):
    """Return a single-element bevel detail list if `width` fits safely on `extent`, else [].
    A 2-segment bevel splits the chamfer in half, so it falls back to 1 segment unless width >= 2.2 * f."""
    seg = int(segments)
    if seg >= 2:
        w2 = fit(max(2.2 * f, width), extent, f)
        if w2:
            return [("bevel", {"edges": edges, "width": w2, "segments": seg})]
        seg = 1
    w = fit(max(f, width), extent, f)
    return [("bevel", {"edges": edges, "width": w, "segments": seg})] if w else []


def palette(rng, base, preset, amount=0.10):
    """Jittered flat colours (plain: the base colours unchanged), in the base dict's order."""
    return {k: jitter_colour(rng, v, 0.0 if preset == "plain" else amount) for k, v in base.items()}


def ensure_distinct_colours(rng, colours, used, fallbacks, preset, amount=0.10):
    """Ensure at least 3 distinct hex colours are present among `used` keys (mutates `colours`)."""
    for key, base_hex in fallbacks:
        if len(dict.fromkeys(colours[u] for u in used)) >= 3:
            break
        if key in used:
            colours[key] = jitter_colour(rng, base_hex, 0.0 if preset == "plain" else amount)
    return colours


def ngon_size(corner_radius, n, height, step=0.005):
    """Exact [sx, sy, sz] for a regular even-sided cyl/cone of circumradius `corner_radius`."""
    if n % 4 == 0:
        w = snap(2.0 * corner_radius * float(np.cos(np.pi / n)), step, 0.02)
        return [w, w, snap(height, step, 0.01)]
    sx = snap(2.0 * corner_radius, step, 0.02)
    sy = snap(sx * float(np.cos(np.pi / n)), step, 0.02)
    return [sx, sy, snap(height, step, 0.01)]


def ngon_vertices(sx, sy, n):
    """Exact (n, 2) xy vertex positions of a kernel cyl/cone with size [sx, sy, ...] (flat side faces -Y)."""
    angles = np.radians(-90.0 - 180.0 / n + np.arange(n) * 360.0 / n)
    raw = np.column_stack([0.5 * np.cos(angles), 0.5 * np.sin(angles)])
    low, high = raw.min(axis=0), raw.max(axis=0)
    centre = 0.5 * (low + high)
    return (raw - centre) / (high - low) * np.array([sx, sy])


def unit(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


def aim_dir(direction, spin=0.0):
    """4x4 rotation taking local +z to `direction` (Euler (0, tilt, az)), after a spin about local z."""
    d = unit(direction)
    tilt = float(np.degrees(np.arccos(np.clip(d[2], -1.0, 1.0))))
    az = float(np.degrees(np.arctan2(d[1], d[0]))) if np.hypot(d[0], d[1]) > 1e-9 else 0.0
    return rigid((0.0, 0.0, 0.0), (0.0, tilt, az)) @ R(0, 0, spin)


def rod_pose(p0, p1, sink0=0.0, sink1=0.0, spin=0.0):
    """(pose 4x4, total length) for a prim along +z running from `p0` to `p1`, extended by sink0/sink1."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    delta = p1 - p0
    length = float(np.linalg.norm(delta))
    d = delta / max(length, 1e-12)
    pose = T(*(p0 - d * sink0)) @ aim_dir(d, spin)
    return pose, length + sink0 + sink1


def min_extent(diag, f):
    """Safe minimum dimension for thin parts (above sliver floor and codec 0.005*D log bound)."""
    return max(0.02, 2.4 * f, 0.0065 * diag)


def run_sampler(make_params, make_bp, budget, levels, start, cfg=None, tries=6):
    """Draw parameters and search LOD; redraw on rare grammar/kernel edge cases."""
    last = None
    for attempt in range(tries):
        p = make_params(attempt)
        try:
            prog, _, bp, _ = fit_budget(lambda lv: make_bp(p, budget, lv), budget, levels, start, cfg)
            return prog, bp
        except ROBUST_ERRORS as e:
            last = e
    raise last
