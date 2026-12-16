"""cottage (buildings_structures): box walls on a plinth, gable (wedge pair by mirror op) or hip (4-sided pyramid)
roof with overhang, roof boards as a linear row, chimney with cap, door with optional porch, windows in rows on
1-2 floors (linear arrays, mirrored to the back wall) and gable-end windows. Footprint 4-10 m.

Tree: plinth -> walls -> (roof -> boards, chimney -> chimney_cap), door -> (door_knob), porch_roof -> porch_posts,
windows (frame -> pane); all roofs, windows and doors stand on the walls (sunk or stacked: contact by construction).
Flush rule: windows and the door are sunk into the wall with their outer faces off every wall plane; the roof is
stacked on the walls (opposite normals); roof boards are proud of the slope by more than the weld distance.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, jitter_colour, snap
from ..parts_buildings_a import add_window, bevel, finish, fitw, loopcuts, nudge, pick

KIND = "cottage"
FAMILY = "buildings_structures"
BUDGETS = ("small", "medium")
TAGS = ("array", "hierarchy")

WALLS = ["#E9E4D6", "#D8C7A3", "#C9A05B", "#9DB0BF", "#C98C6B"]
ROOFS = ["#A8452F", "#4F5A66", "#B89B5E", "#4E7A52", "#7A3B2E"]
BASE = {"trim": "#5A3A24", "glass": "#7FB6D6", "stone": "#8D8F94", "knob": "#E0B040"}

# level of detail (monotone in triangles): wall/plinth/roof loopcuts, roof boards (rows x pieces), frame bevel, door panel,
# chimney-cap bevel, ridge cap, shutters, corner quoin rows
LEVELS = [
    {"wcut": 0, "boards": 0, "fbevel": False, "panel": False, "pcut": 0, "ridge": False, "cbevel": False, "rcut": 0, "shut": False, "quoin": 0, "pieces": 1},
    {"wcut": 0, "boards": 6, "fbevel": False, "panel": False, "pcut": 0, "ridge": False, "cbevel": False, "rcut": 0, "shut": False, "quoin": 0, "pieces": 1},
    {"wcut": 1, "boards": 8, "fbevel": False, "panel": True, "pcut": 1, "ridge": True, "cbevel": False, "rcut": 0, "shut": False, "quoin": 0, "pieces": 1},
    {"wcut": 1, "boards": 10, "fbevel": False, "panel": True, "pcut": 1, "ridge": True, "cbevel": True, "rcut": 1, "shut": False, "quoin": 2, "pieces": 1},
    {"wcut": 1, "boards": 12, "fbevel": True, "panel": True, "pcut": 1, "ridge": True, "cbevel": True, "rcut": 1, "shut": False, "quoin": 3, "pieces": 1},
    {"wcut": 1, "boards": 14, "fbevel": True, "panel": True, "pcut": 1, "ridge": True, "cbevel": True, "rcut": 2, "shut": True, "quoin": 3, "pieces": 1},
    {"wcut": 2, "boards": 18, "fbevel": True, "panel": True, "pcut": 2, "ridge": True, "cbevel": True, "rcut": 2, "shut": True, "quoin": 4, "pieces": 1},
    {"wcut": 2, "boards": 22, "fbevel": True, "panel": True, "pcut": 2, "ridge": True, "cbevel": True, "rcut": 3, "shut": True, "quoin": 5, "pieces": 1},
    {"wcut": 3, "boards": 28, "fbevel": True, "panel": True, "pcut": 3, "ridge": True, "cbevel": True, "rcut": 4, "shut": True, "quoin": 6, "pieces": 1},
    {"wcut": 3, "boards": 32, "fbevel": True, "panel": True, "pcut": 3, "ridge": True, "cbevel": True, "rcut": 5, "shut": True, "quoin": 7, "pieces": 1},
    {"wcut": 4, "boards": 32, "pieces": 2, "fbevel": True, "panel": True, "pcut": 4, "ridge": True, "cbevel": True, "rcut": 6, "shut": True, "quoin": 8},
    {"wcut": 5, "boards": 32, "pieces": 3, "fbevel": True, "panel": True, "pcut": 5, "ridge": True, "cbevel": True, "rcut": 8, "shut": True, "quoin": 9},
]
START = {"small": 2, "medium": 7}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    p["W"] = snap(draw(rng, preset, 7.0, 4.0, 10.0))
    p["D"] = snap(max(3.6, p["W"] * draw(rng, preset, 0.72, 0.55, 0.9)))
    p["floors"] = draw_int(rng, preset, 2 if budget == "medium" else 1, 1, 2)
    if budget == "medium" and preset != "plain" and chance(rng, 0.3):
        p["floors"] = 1
    p["hf"] = snap(draw(rng, preset, 2.8, 2.6, 3.1))
    p["hp"] = snap(draw(rng, preset, 0.4, 0.25, 0.6))
    p["g"] = snap(draw(rng, preset, 0.14, 0.1, 0.2), 0.01)
    p["ov"] = snap(draw(rng, preset, 0.55, 0.35, 0.9))
    p["angle"] = snap(draw(rng, preset, 36.0, 24.0, 47.0), 0.5)
    p["hip"] = False if plain else chance(rng, 0.3)
    p["margin"] = snap(draw(rng, preset, 1.0, 0.85, 1.25))
    p["ww"] = snap(draw(rng, preset, 0.85, 0.65, 1.05))
    p["wh"] = snap(draw(rng, preset, 1.1, 0.9, 1.3))
    p["sill"] = snap(draw(rng, preset, 0.9, 0.75, 1.0))
    p["door_side"] = 1.0 if (plain or chance(rng, 0.5)) else -1.0
    p["dw"] = snap(draw(rng, preset, 1.0, 0.85, 1.15))
    p["margin"] = max(p["margin"], snap((p["dw"] + 0.9) / 2 + 0.3))
    p["dh"] = snap(draw(rng, preset, 2.05, 1.9, 2.2))
    p["porch"] = True if (plain or preset == "hard") else chance(rng, 0.45)
    p["chimney"] = True if plain else chance(rng, 0.85)
    p["chim_x"] = draw(rng, preset, 0.32, 0.25, 0.4) * (1.0 if (plain or chance(rng, 0.5)) else -1.0)
    p["chim_y"] = draw(rng, preset, 0.15, -0.3, 0.3)
    p["cw"] = snap(draw(rng, preset, 0.75, 0.55, 1.0))
    p["side_win"] = True if plain else chance(rng, 0.7)
    p["boards_on"] = True if plain else chance(rng, 0.8)
    p["knob"] = True if (plain or preset == "hard") else chance(rng, 0.6)
    wall, roof = pick(rng, WALLS), pick(rng, ROOFS)
    colours = {"wall": wall, "roof": roof}
    colours.update({k: jitter_colour(rng, v, 0.0 if plain else 0.1) for k, v in BASE.items()})
    colours["wall"] = jitter_colour(rng, wall, 0.0 if plain else 0.06)
    colours["roof"] = jitter_colour(rng, roof, 0.0 if plain else 0.08)
    p["colours"] = colours
    return p


def _blueprint(p, budget, lv):
    W, D, hf, hp, g, ov = p["W"], p["D"], p["hf"], p["hp"], p["g"], p["ov"]
    fl = p["floors"]
    Hw = fl * hf
    diag = float(np.linalg.norm([W + 2 * ov, D + 2 * ov, hp + Hw + 0.5 * D]))
    f = feature_floor(diag)
    proud = max(0.05, f)
    c = p["colours"]
    bp = Blueprint(KIND, budget, c)

    bp.add(PartSpec("plinth", "plinth", None, "stone", {"type": "box", "size": [W + 2 * g, D + 2 * g, hp]},
                    attach="ground", details=loopcuts("z", lv["pcut"]), world=np.eye(4)))
    wd = loopcuts("z", lv["wcut"]) + loopcuts("x", lv["wcut"])
    bp.add(PartSpec("walls", "walls", "plinth", "wall", {"type": "box", "size": [W, D, Hw]}, attach="top_face",
                    details=wd, world=T(0, 0, hp)))
    z0 = hp + Hw                                   # eave height
    hs = D / 2 + ov
    rise = snap(hs * np.tan(np.radians(p["angle"])), 0.01)
    L = W + 2 * ov
    # roof (stacked on the walls)
    if not p["hip"]:
        bp.add(PartSpec("roof", "roof", "walls", "roof", {"type": "wedge", "size": [L, hs, rise]}, attach="top_face",
                        pre=T(0, -hs / 2, 0), details=loopcuts("z", lv["rcut"]), mirror_ops=["y"], world=T(0, 0, z0)))
    else:
        bp.add(PartSpec("roof", "roof", "walls", "roof", {"type": "cone", "segments": 4, "size": [L, D + 2 * ov, rise]},
                        attach="top_face", details=loopcuts("z", lv["rcut"]), world=T(0, 0, z0)))
    th = np.arctan2(rise, hs)
    if not p["hip"] and p["boards_on"] and lv["boards"]:
        n, k = lv["boards"], lv["pieces"]   # a 2-D array: rows up the slope x pieces along it
        t = max(0.05, 1.4 * f)                       # board thickness; the slope is sunk into by 0.5 t
        step = (np.hypot(hs, rise) - 0.35 * f) / (n + 0.6)
        bw = max(1.5 * f, 0.62 * step)
        bl = L - 0.2 - 0.1 * W
        gap = 0.08
        piece = (bl - (k - 1) * gap) / k
        n_ = np.array([0.0, -np.sin(th), np.cos(th)])
        s0 = np.array([0.0, -hs, 0.0]) + 0.55 * step * np.array([0.0, np.cos(th), np.sin(th)])
        pre = T(*(s0 - 0.5 * t * n_ + np.array([-bl / 2 + piece / 2, 0.0, 0.0]))) @ R(np.degrees(th), 0, 0)
        off = step * np.array([0.0, np.cos(th), np.sin(th)])
        arrays = [{"mode": "linear", "count": n, "offset": [0.0, off[1], off[2]]}]
        if k > 1:
            arrays.append({"mode": "linear", "count": k, "offset": [piece + gap, 0.0, 0.0]})
        bp.add(PartSpec("boards", "roof_board", "roof", "roof", {"type": "box", "size": [piece, bw, t]},
                        attach="slope_proud", pre=pre, arrays=arrays, mirror_ops=["y"], world=T(0, 0, z0)))
    if not p["hip"] and lv["ridge"] and p["boards_on"]:
        rw = max(0.18, 4 * f)
        bp.add(PartSpec("ridge", "ridge_cap", "roof", "trim", {"type": "box", "size": [L + 0.08, rw, 1.2 * rw]},
                        attach="ridge", world=T(0, 0, z0 + rise - 0.6 * rw + 0.4 * rw)))

    # chimney (sunk into the roof, rises above the ridge) with a stacked cap
    if p["chimney"]:
        cw = p["cw"]
        cd = snap(0.8 * cw, 0.01)
        cx = p["chim_x"] * W
        cy = 0.0 if p["hip"] else p["chim_y"] * hs * 0.8
        zb = z0 + 0.03
        ch = rise + max(0.6, 0.25 * rise) - 0.03
        bp.add(PartSpec("chimney", "chimney", "roof", "stone", {"type": "box", "size": [cw, cd, ch]},
                        attach="sunk_in_roof", world=T(cx, cy, zb)))
        cap_h = max(0.14, 3 * f)
        capd = [bevel("top_ring", min(0.3 * cap_h, 0.04), 1)] if lv["cbevel"] and cap_h > 6 * f else []
        bp.add(PartSpec("chimney_cap", "chimney_cap", "chimney", "trim",
                        {"type": "box", "size": [cw + 0.16, cd + 0.16, cap_h]}, attach="top_face", details=capd,
                        world=T(cx, cy, zb + ch)))

    # door on the front wall (-y), at the end column; optional porch
    ncol = int(np.clip(np.floor((W - 2 * p["margin"]) / 1.9) + 1, 2, 5))
    pc = (W - 2 * p["margin"]) / (ncol - 1)
    xs = [-W / 2 + p["margin"] + j * pc for j in range(ncol)]
    dcol = ncol - 1 if p["door_side"] > 0 else 0
    xd = xs[dcol]
    dw, dh = p["dw"], min(p["dh"], hf - 0.75)
    dt = 2 * proud
    dd = []
    if lv["panel"]:
        w = fitw(max(f, 0.12 * dw), dw, f)
        if w:
            dd = [("extrude", {"faces": "side_-y", "distance": round(max(f * 0.5, 0.03), 4), "inset": w})]
    bp.add(PartSpec("door", "door", "walls", "trim", {"type": "box", "size": [dw, dt, dh + 0.03]}, attach="wall_face_sunk",
                    details=dd, world=T(xd, -D / 2, hp - 0.03)))
    if p["knob"]:
        kn = max(0.08, 2.5 * f)
        bp.add(PartSpec("door_knob", "handle", "door", "knob", {"type": "box", "size": [kn, kn, kn]},
                        attach="door_face", world=T(xd + 0.38 * dw, -D / 2 - proud - 0.4 * kn + 0.0, hp + 0.95)))
    if p["porch"]:
        pw = dw + 0.9
        fw_ = max(0.08, 2.5 * f)
        pair_ = p["ww"] + 2 * fw_ + 0.1 + 0.18
        edges = [x + s * pair_ / 2 + t * 0.09 for x in xs for s in (-1, 1) for t in (-1, 1)]
        pw = 2 * (nudge(pw / 2, [abs(e - xd) for e in edges]))
        pd = snap(1.0 + 0.25 * dw, 0.01)
        qk = lv["quoin"]
        planes = [hp + 0.2 + j * ((Hw - 0.45 - (qk - 1) * 0.04) / qk + 0.04) + e for j in range(qk) for e in (0.0, (Hw - 0.45 - (qk - 1) * 0.04) / qk)] if qk else []
        zr = nudge(hp + dh + 0.12, planes)
        pr = max(0.22, min(0.5 * pd, hf - dh - 0.25))
        sink = 0.05
        bp.add(PartSpec("porch_roof", "porch_roof", "walls", "roof", {"type": "wedge", "size": [pw, pd + sink, pr]},
                        attach="wall_face_sunk", world=T(xd, -D / 2 - pd / 2 + sink / 2, zr)))
        pp = max(0.2, 4 * f)
        px = pw / 2 - pp / 2 - 0.05
        bp.add(PartSpec("porch_posts", "post", "porch_roof", "trim", {"type": "box", "size": [pp, pp, zr - 0.0]},
                        attach="under_roof", pre=T(-px, -D / 2 - pd + pp / 2 + 0.05, 0),
                        arrays=[{"mode": "linear", "count": 2, "offset": [round(2 * px, 4), 0.0, 0.0]}],
                        world=T(xd, 0, 0)))

    # windows: ground row (not the door column), upper row (all columns); mirrored to the back wall
    ww, wh = p["ww"], min(p["wh"], hf - p["sill"] - 0.3)
    fw = max(0.08, 2.5 * f)
    fseg = 2 if lv["wcut"] >= 4 else 1
    fd = [bevel("all", min(0.3 * fw, 0.04), fseg)] if lv["fbevel"] and fw > 4 * f else []
    qb = 0 if lv["quoin"] < 6 else (1 if lv["quoin"] < 8 else 2)
    qd = [bevel("all", 0.05, qb)] if qb else []
    sd = [bevel("all", 0.04, 1)] if qb else []
    wc = (ww, wh)
    ground = [x for j, x in enumerate(xs) if j != dcol]
    garr = [{"mode": "linear", "count": len(ground), "offset": [round(pc, 4), 0.0, 0.0]}] if len(ground) > 1 else []
    add_window(bp, "win_g", "walls", ("trim", "glass"), wc, fw, proud, T(min(ground), -D / 2, hp + p["sill"] - fw),
               garr, ["y"], world=np.eye(4), details=fd)
    if fl > 1:
        add_window(bp, "win_u", "walls", ("trim", "glass"), wc, fw, proud,
                   T(xs[0], -D / 2, hp + hf + p["sill"] - fw),
                   [{"mode": "linear", "count": ncol, "offset": [round(pc, 4), 0.0, 0.0]}], ["y"],
                   world=np.eye(4), details=fd)
    if p["side_win"]:
        arrays = [{"mode": "linear", "count": fl, "offset": [0.0, 0.0, hf]}] if fl > 1 else []
        add_window(bp, "win_s", "walls", ("trim", "glass"), wc, fw, proud,
                   T(W / 2, 0, hp + p["sill"] - fw) @ R(0, 0, 90), arrays, ["x"], world=np.eye(4), details=fd)
    if lv["shut"]:
        sw, sg = 0.18, 0.05
        pair = ww + 2 * fw + 2 * sg + sw             # centre to centre of the two shutters of one window
        st = 2.4 * proud
        yz = -D / 2 - 0.2 * proud
        sh = wh + 2 * fw

        def shutters(name, x_first, z, count):
            arrays = [{"mode": "linear", "count": 2, "offset": [round(pair, 4), 0.0, 0.0]}]
            if count > 1:
                arrays.append({"mode": "linear", "count": count, "offset": [round(pc, 4), 0.0, 0.0]})
            bp.add(PartSpec(name, "shutter", "walls", "trim", {"type": "box", "size": [sw, st, sh]},
                            attach="wall_face_sunk", pre=T(x_first - pair / 2, yz, z), arrays=arrays, details=list(sd),
                            mirror_ops=["y"], world=np.eye(4)))
        shutters("shutters_g", min(ground), hp + p["sill"] - fw, len(ground))
        if fl > 1:
            shutters("shutters_u", xs[0], hp + hf + p["sill"] - fw, ncol)
    if lv["quoin"]:
        k, qa, gz = lv["quoin"], 0.45, 0.04
        avail = Hw - 0.45
        qh = (avail - (k - 1) * gz) / k
        bp.add(PartSpec("quoins", "quoin", "walls", "stone", {"type": "box", "size": [qa, qa, round(qh, 4)]},
                        attach="corner_sunk", pre=T(W / 2 - qa / 2 + proud, -(D / 2 - qa / 2 + proud), hp + 0.2), details=list(qd),
                        arrays=[{"mode": "linear", "count": k, "offset": [0.0, 0.0, round(qh + gz, 4)]}],
                        mirror_ops=["x", "y"], world=np.eye(4)))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    return finish(KIND, BUDGETS, _params, _blueprint, LEVELS, START, rng, budget, preset, cfg)
