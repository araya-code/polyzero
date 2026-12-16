"""windmill (buildings_structures): tapered round (8/12/16-sided) or square tower with a door, windows (rows, radial
copies on the four sides), stone bands, a cap (ring + cone/pyramid roof), a horizontal axle with a hub, and 4-6
lattice sails in a radial array around the axle (stock, two rails, battens in a linear row), optional tail pole.
6-15 m tower and cap; sails turned by a phase angle (so they are tilted).

Tree: tower -> (door, windows, bands, cap_base -> roof -> axle -> hub -> stocks -> sail_rails -> battens, tail_pole).
Flush rule: door and windows are sunk into the leaning wall and tilted with it (their faces never share the wall's
plane); bands are wider than the wall; the cap is stacked on the tower top; sail rails are thinner than the stock
(different y planes), battens thinner again.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, jitter_colour, snap
from ..parts_buildings_a import aim, bevel, finish, loopcuts, pick

KIND = "windmill"
FAMILY = "buildings_structures"
BUDGETS = ("medium",)
TAGS = ("array", "tilted", "thin", "open_frame", "hierarchy")

TOWERS = ["#E6DFCF", "#B88F6A", "#C7B7A0", "#9A9A94", "#D9C7A0"]
ROOFS = ["#4A3B33", "#7A3B2E", "#5E6B73", "#8A7A52"]
SAILS = ["#D9C9A3", "#E8DEC8", "#C9B48A", "#BBAA8C"]
BASE = {"wood": "#5A3A24", "glass": "#33414F", "band": "#8A5A3C"}

# level of detail: tower segments (round), tower/roof loopcuts, battens per sail, window/door bevel, stock/rail cuts
LEVELS = [
    {"seg": 8, "tcut": 0, "rcut": 0, "nb": 6, "wb": 0, "scut": 0},
    {"seg": 8, "tcut": 1, "rcut": 0, "nb": 8, "wb": 0, "scut": 0},
    {"seg": 12, "tcut": 2, "rcut": 1, "nb": 10, "wb": 0, "scut": 0},
    {"seg": 12, "tcut": 3, "rcut": 1, "nb": 12, "wb": 1, "scut": 0},
    {"seg": 12, "tcut": 4, "rcut": 2, "nb": 14, "wb": 1, "scut": 1},
    {"seg": 16, "tcut": 5, "rcut": 2, "nb": 16, "wb": 1, "scut": 1},
    {"seg": 16, "tcut": 6, "rcut": 3, "nb": 20, "wb": 1, "scut": 2},
    {"seg": 16, "tcut": 8, "rcut": 4, "nb": 24, "wb": 1, "scut": 3},
    {"seg": 16, "tcut": 10, "rcut": 5, "nb": 28, "wb": 1, "scut": 4},
    {"seg": 16, "tcut": 14, "rcut": 6, "nb": 32, "wb": 1, "scut": 6},
]
START = {"medium": 4}


def _params(rng, budget, preset):
    p = {}
    plain, hard = preset == "plain", preset == "hard"
    p["H"] = snap(draw(rng, preset, 10.0, 6.0, 15.0))
    p["square"] = False if plain else chance(rng, 0.3)
    p["ratio"] = draw(rng, preset, 0.42, 0.34, 0.55)
    p["taper"] = round(draw(rng, preset, 0.62, 0.5, 0.78), 3)
    p["roof_h"] = draw(rng, preset, 0.2, 0.15, 0.28)
    p["door_w"] = snap(draw(rng, preset, 1.0, 0.85, 1.3))
    p["door_h"] = snap(draw(rng, preset, 2.0, 1.8, 2.3))
    p["win_rows"] = draw_int(rng, preset, 2, 1, 3)
    p["win_w"] = snap(draw(rng, preset, 0.6, 0.45, 0.85), 0.01)
    p["win_h"] = snap(draw(rng, preset, 0.85, 0.65, 1.1), 0.01)
    p["bands"] = draw_int(rng, preset, 1, 0, 2)
    p["sails"] = 4 if plain else int(rng.choice([4, 5, 6]))
    p["phase"] = snap(draw(rng, preset, 45.0, 10.0, 80.0), 2.5) if plain else \
        (snap(float(rng.uniform(12.5, 75.0)), 2.5) if hard else snap(float(rng.uniform(0.0, 80.0)), 2.5))
    p["Ls"] = draw(rng, preset, 0.75, 0.6, 0.88)             # sail length / hub height
    p["sw"] = draw(rng, preset, 0.17, 0.13, 0.22)            # sail width / sail length
    p["tail"] = False if plain else chance(rng, 0.8 if hard else 0.5)
    p["tail_angle"] = snap(float(rng.uniform(35.0, 55.0)), 2.5)
    twr, roof, sail = pick(rng, TOWERS), pick(rng, ROOFS), pick(rng, SAILS)
    j = 0.0 if plain else 0.07
    c = {"tower": jitter_colour(rng, twr, j), "roof": jitter_colour(rng, roof, j), "sail": jitter_colour(rng, sail, j)}
    c.update({k: jitter_colour(rng, v, j) for k, v in BASE.items()})
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    H = p["H"]
    Ht = snap(0.78 * H)
    d_lo, d_hi = max(3.0, 0.34 * Ht), max(3.75, 0.55 * Ht)     # a small mill still needs 3 m for its door:
    Db = d_lo + (p["ratio"] - 0.34) / 0.21 * (d_hi - d_lo)     # the drawn ratio is spread over what is possible
    ft = p["taper"]
    square = p["square"]
    n = 4 if square else lv["seg"]
    hcb = max(0.3, 0.03 * H)
    Hroof = p["roof_h"] * H
    Dt = Db * ft
    Dc = Dt + 0.5
    Dr = Dc + 0.5
    zh = Ht + hcb + 0.3 * Hroof                    # axle height
    Ls = min(p["Ls"] * zh, 0.9 * zh)
    ysail = -(max(Db, Dr) / 2 + 0.5)
    diag = float(np.linalg.norm([2 * Ls, abs(ysail) + Dr, zh + Ls]))
    f = feature_floor(diag)
    proud = max(0.06, f)
    c = p["colours"]
    bp = Blueprint(KIND, budget, c)

    def D(z):
        return Db * (1.0 + (ft - 1.0) * z / Ht)

    eps = float(np.degrees(np.arctan((Db - Dt) / 2 / Ht)))           # wall lean from the vertical
    tprim = {"type": "box", "size": [Db, Db, Ht]} if square else {"type": "cyl", "segments": n, "size": [Db, Db, Ht]}
    td = [("taper", {"axis": "z", "factor": ft})] + loopcuts("z", lv["tcut"])
    bp.add(PartSpec("tower", "tower", None, "tower", tprim, attach="ground", details=td, world=np.eye(4)))

    # door on the front wall, tilted with it; its bottom 4 cm above the ground (never flush with the base plane)
    dw, dh = p["door_w"], min(p["door_h"], 0.4 * Ht)
    z0 = 0.04
    yd = -D(z0) / 2 - 0.2 * proud
    wd = [bevel("all", min(0.25 * dw, 0.5 * proud), 1)] if lv["wb"] and dw > 6 * f else []
    bp.add(PartSpec("door", "door", "tower", "wood", {"type": "box", "size": [dw, 2.4 * proud, dh]},
                    attach="wall_face_sunk", details=wd, world=T(0, yd, z0) @ R(-eps, 0, 0)))

    # windows: rows up the leaning wall, radial copies on the four sides
    ww, wh = p["win_w"], p["win_h"]
    zmin, zmax = dh + 0.9, Ht - 0.9 - wh
    rows = max(1, min(p["win_rows"], int((zmax - zmin) // (wh + 0.4)) + 1)) if zmax > zmin else 1
    zw = zmin if rows == 1 else zmin
    pz = (zmax - zmin) / (rows - 1) if rows > 1 else 0.0
    if rows == 1:
        zw = 0.5 * (zmin + zmax)
    yw = -D(zw) / 2 - 0.2 * proud
    arrays = []
    if rows > 1:
        arrays.append({"mode": "linear", "count": rows, "offset": [0.0, round((D(zw) - D(zw + pz)) / 2, 4), round(pz, 4)]})
    arrays.append({"mode": "radial", "count": 4, "axis": "z", "angle": 360})
    wbv = [bevel("all", min(0.25 * ww, 0.5 * proud), 1)] if lv["wb"] and ww > 6 * f else []
    bp.add(PartSpec("windows", "window", "tower", "glass", {"type": "box", "size": [ww, 2.4 * proud, wh]},
                    attach="wall_face_sunk", details=wbv, pre=T(0, yw, zw) @ R(-eps, 0, 0), arrays=arrays,
                    world=np.eye(4)))

    # stone bands (wider than the wall, thick enough that most of their volume is not buried skin)
    for i in range(p["bands"]):
        zb = Ht * (0.3 if p["bands"] == 1 else (0.28, 0.62)[i])
        r = D(zb) / 2
        hb = max(0.3, 0.12 * r)
        Dring = D(zb) + 0.26
        prim = {"type": "box", "size": [Dring, Dring, hb]} if square else \
            {"type": "cyl", "segments": n, "size": [Dring, Dring, hb]}
        bp.add(PartSpec(f"band_{i}", "band", "tower", "band", prim, attach="wrap_wall", world=T(0, 0, zb)))

    # cap: ring stacked on the tower top, roof stacked on the ring
    cprim = {"type": "box", "size": [Dc, Dc, hcb]} if square else {"type": "cyl", "segments": n, "size": [Dc, Dc, hcb]}
    bp.add(PartSpec("cap_base", "cap", "tower", "wood", cprim, attach="top_face", world=T(0, 0, Ht)))
    rprim = {"type": "cone", "segments": 4 if square else n, "size": [Dr, Dr, Hroof]}
    bp.add(PartSpec("roof", "roof", "cap_base", "roof", rprim, attach="top_face", details=loopcuts("z", lv["rcut"]),
                    world=T(0, 0, Ht + hcb)))

    # axle (from inside the roof to the sail plane) and hub disc
    da = max(0.3, 4 * f)
    y0 = 0.2 * Dr / 2
    La = y0 - ysail
    bp.add(PartSpec("axle", "axle", "roof", "wood", {"type": "cyl", "segments": 8, "size": [da, da, round(La, 4)]},
                    attach="through_roof", world=T(0, y0, zh) @ R(90, 0, 0)))
    dd = max(0.8, 2.5 * da)
    th = max(0.25, 0.4 * da)
    bp.add(PartSpec("hub", "hub", "axle", "band", {"type": "cyl", "segments": 8, "size": [dd, dd, th]},
                    attach="axle_end", world=T(0, ysail + th / 2, zh) @ R(90, 0, 0)))

    # sails: stock, two rails and battens, N copies around the axle (y axis), turned by `phase`
    N = p["sails"]
    sd = max(0.14, 2.2 * f)
    sdy = max(0.1, 1.6 * f)
    bwid = p["sw"] * Ls
    rr = max(0.1, 1.6 * f)
    z_in = max(0.16 * Ls, 1.25 * (sd / 2 + bwid) / float(np.tan(np.radians(0.8 * 360.0 / N))))
    Lf = Ls - z_in - 0.05 * Ls
    pre = R(0, p["phase"], 0)
    rot = pre[:3, :3]
    sailpose = T(0, ysail, zh)
    sdets = loopcuts("z", lv["scut"])
    zs0 = max(0.25 * dd, 0.12)
    bp.add(PartSpec("stocks", "sail_stock", "hub", "sail", {"type": "box", "size": [sd, sdy, round(Ls - zs0, 4)]},
                    attach="hub_face", details=list(sdets), pre=pre @ T(0, 0, zs0), arrays=[{"mode": "radial", "count": N, "axis": "y", "angle": 360}],
                    world=sailpose))
    rdy = 0.7 * sdy
    xr = sd / 2 + rr / 2 - 0.02
    bp.add(PartSpec("sail_rails", "sail_rail", "stocks", "wood", {"type": "box", "size": [rr, rdy, round(Lf, 4)]},
                    attach="beside_stock", details=list(sdets), pre=pre @ T(xr, 0, z_in),
                    arrays=[{"mode": "linear", "count": 2, "offset": [round(float(v), 4) for v in rot @ np.array([bwid - rr, 0.0, 0.0])]},
                            {"mode": "radial", "count": N, "axis": "y", "angle": 360}], world=sailpose))
    bb = max(0.07, 1.3 * f)
    nb = max(2, min(lv["nb"], int((Lf - bb - 0.04) // (bb + 0.03)) + 1))
    pb = (Lf - bb - 0.04) / (nb - 1)
    bdy = 0.45 * sdy
    xb = sd / 2 + bwid / 2 - 0.02
    bp.add(PartSpec("battens", "batten", "sail_rails", "sail", {"type": "box", "size": [round(bwid - rr + 0.04, 4), bdy, bb]},
                    attach="between_rails", pre=pre @ T(xb, 0, z_in + 0.02),
                    arrays=[{"mode": "linear", "count": nb, "offset": [round(float(v), 4) for v in rot @ np.array([0.0, 0.0, pb])]},
                            {"mode": "radial", "count": N, "axis": "y", "angle": 360}], world=sailpose))

    if p["tail"]:
        al = np.radians(p["tail_angle"])
        w = max(0.16, 3 * f)
        start = np.array([0.0, 0.5 * Dc - 0.1, Ht + 0.5 * hcb])
        u = np.array([0.0, np.cos(al), -np.sin(al)])
        zend = 0.5 * w * np.cos(al)
        length = (start[2] - zend) / np.sin(al)
        pose, _ = aim(start - 0.3 * u, start + length * u)
        bp.add(PartSpec("tail_pole", "tail_pole", "cap_base", "wood", {"type": "box", "size": [w, w, round(length + 0.3, 4)]},
                        attach="cap_back_sunk", world=pose))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    return finish(KIND, BUDGETS, _params, _blueprint, LEVELS, START, rng, budget, preset, cfg)
