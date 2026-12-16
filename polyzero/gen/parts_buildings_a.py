"""Helpers shared by the buildings-A kinds (cottage, footbridge, windmill, water_tower, market_stall, lighthouse).

Pure functions of numbers and numpy arrays; no set iteration, no module-level state.
"""
import numpy as np

from .grammar import Blueprint, PartSpec, T, fit_budget, rigid

FLAT = np.eye(4)


def loopcuts(axis, m, lo=0.0, hi=1.0):
    """m equally spaced loopcuts along `axis` between the fractions lo and hi of the part's extent."""
    return [("loopcut", {"axis": axis, "position": round(lo + (hi - lo) * (j + 1) / (m + 1), 4)}) for j in range(m)]


def fitw(width, extent, f):
    """A bevel/inset width that leaves a face at least 1.5 f wide across `extent`, or None (skip the detail)."""
    return round(width, 4) if extent - 2 * width >= 1.5 * f else None


def bevel(edges, width, segments=1):
    return ("bevel", {"edges": edges, "width": round(width, 4), "segments": segments})


def aim(p0, p1):
    """4x4 rigid transform with its origin at p0 and its z axis pointing to p1; and the distance |p1 - p0|.
    The x axis is horizontal (deterministic roll)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    length = float(np.linalg.norm(d))
    z = d / length
    if abs(z[2]) > 0.9999:
        x = np.array([1.0, 0.0, 0.0])
    else:
        x = np.cross([0.0, 0.0, 1.0], z)
        x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, p0
    return m, length


def beam(p0, p1, extend=0.0):
    """(pose, length) of a box beam whose axis runs p0 -> p1, both ends extended by `extend` (buried in what it
    joins). The prim is [w, d, length] with its origin at the bottom centre: pose puts that on p0."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    return aim(p0 - extend * u, p1 + extend * u)


def ring_point(radius, deg):
    a = np.radians(deg)
    return np.array([radius * np.cos(a), radius * np.sin(a)])


def pick(rng, items):
    """Deterministic choice from a list (an integer draw: never iterates a set)."""
    return items[int(rng.integers(0, len(items)))]


def add_window(bp, name, parent, colours, size, frame_w, proud, pre, arrays, mirrors, world=None, details=None,
               pane_details=None, role="window"):
    """A window as two parts: a trim frame (sunk into the wall, `proud` outside it) and a glass pane in front of it.
    size = (w, h) of the glass; the pane's plane lies on the frame's -y side (windows face -y; mirror ops flip them).
    `pre` puts the frame's prim (origin: bottom centre, centre plane = the wall face) on the wall: frame y in
    [-proud, +proud] about the wall face, pane y in [-1.6 proud, +0.6 proud]: no two faces share a plane."""
    w, h = size
    t_frame = 2.0 * proud
    t_pane = 2.2 * proud
    fw = frame_w
    world = FLAT if world is None else world
    bp.add(PartSpec(f"{name}_frame", f"{role}_frame", parent, colours[0],
                    {"type": "box", "size": [w + 2 * fw, t_frame, h + 2 * fw]}, attach="wall_face_sunk", pre=pre,
                    details=list(details or []), arrays=list(arrays), mirror_ops=list(mirrors), world=world))
    pre_p = pre @ T(0, -0.5 * proud, fw)  # outwards by half a proud; the pane's bottom is the frame's inner edge
    bp.add(PartSpec(f"{name}_pane", role, f"{name}_frame", colours[1],
                    {"type": "box", "size": [w, t_pane, h]}, attach="frame_face_sunk", pre=pre_p,
                    details=list(pane_details or []), arrays=list(arrays), mirror_ops=list(mirrors), world=world))


def finish(kind, budgets, params, blueprint, levels, start, rng, budget, preset, cfg):
    """sample()/blueprint() shared body: draw the parameters, search the level of detail for the tier."""
    if budget not in budgets:
        raise ValueError(f"{kind}: budget {budget} not in {budgets}")
    p = params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: blueprint(p, budget, lv), budget, levels, start[budget], cfg)
    return prog, bp


def nudge(value, avoid, gap=0.006, step=0.011):
    """`value` moved up in `step`s until it is `gap` away from every number in `avoid` (keeps two planes that
    would otherwise coincide by chance from sharing a plane: the flush rule)."""
    for _ in range(8):
        if all(abs(value - a) >= gap for a in avoid):
            break
        value += step
    return value
