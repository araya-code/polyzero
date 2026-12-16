"""lighthouse (buildings_structures): a tapered round tower of 2-6 stacked stripe sections (alternating colours) on a
plinth, a stepped cornice and a gallery deck with a ring of railing posts (radial array) and two handrails, a glazed
lantern room (glass drum with radial mullions between two rings), a cone or dome cap with a finial, small windows
in radial rows, and an optional keeper's hut at the base. 8-30 m tall.

Tree: plinth -> sec_0 -> sec_1 ... -> (windows, cornice_a -> cornice_b -> deck -> (posts -> rails, lantern_base -> glass ->
(mullions, lantern_top -> cap -> finial))), hut -> (hut_roof, hut_door).
Flush rule: the stripe sections are stacked (opposite facings); every section's bottom diameter equals the one below's
top diameter by construction; windows are sunk into the leaning wall and tilted with it.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, jitter_colour, snap
from ..parts_buildings_a import bevel, finish, loopcuts, pick

KIND = "lighthouse"
FAMILY = "buildings_structures"
BUDGETS = ("medium",)
TAGS = ("array", "thin", "axisym", "open_frame", "hierarchy")

STRIPE_A = ["#F2EEE4", "#EAE4D2", "#F4F0E6"]
STRIPE_B = ["#C0392B", "#1F2933", "#2E6F95", "#D9A441"]
STEELS = ["#4D5359", "#3F4A52", "#5F5A52"]
ROOFS = ["#7A3B2E", "#2E3A44", "#4A3B33", "#3E5C45"]
ACCENTS = ["#D9A441", "#C0392B", "#E8E1C8"]
GLASS = ["#6FA3B8", "#8FB8C8", "#5E8FA6"]

# level of detail: tower segments, loopcuts per section, railing posts, mullions, torus segments/minor, window bevel,
# post/mullion bevel segments, sphere rings
LEVELS = [
    {"seg": 12, "tcut": 0, "posts": 12, "mull": 8, "rseg": 16, "rm": 4, "wb": 0, "pb": 0, "rings": 8},
    {"seg": 12, "tcut": 1, "posts": 16, "mull": 8, "rseg": 16, "rm": 4, "wb": 0, "pb": 0, "rings": 8},
    {"seg": 16, "tcut": 1, "posts": 16, "mull": 10, "rseg": 16, "rm": 4, "wb": 0, "pb": 1, "rings": 8},
    {"seg": 16, "tcut": 2, "posts": 20, "mull": 12, "rseg": 16, "rm": 4, "wb": 1, "pb": 1, "rings": 10},
    {"seg": 16, "tcut": 3, "posts": 24, "mull": 12, "rseg": 16, "rm": 6, "wb": 1, "pb": 1, "rings": 10},
    {"seg": 16, "tcut": 3, "posts": 24, "mull": 16, "rseg": 16, "rm": 6, "wb": 1, "pb": 1, "rings": 12},
    {"seg": 16, "tcut": 4, "posts": 28, "mull": 16, "rseg": 16, "rm": 6, "wb": 1, "pb": 1, "rings": 12},
    {"seg": 16, "tcut": 5, "posts": 32, "mull": 16, "rseg": 16, "rm": 8, "wb": 1, "pb": 1, "rings": 14},
    {"seg": 16, "tcut": 7, "posts": 32, "mull": 16, "rseg": 16, "rm": 8, "wb": 1, "pb": 1, "rings": 16},
    {"seg": 16, "tcut": 9, "posts": 32, "mull": 16, "rseg": 16, "rm": 8, "wb": 1, "pb": 1, "rings": 16},
]
START = {"medium": 3}


def _params(rng, budget, preset):
    p = {}
    plain, hard = preset == "plain", preset == "hard"
    p["H"] = snap(draw(rng, preset, 18.0, 8.0, 30.0))
    p["dr"] = draw(rng, preset, 0.2, 0.15, 0.26)               # base diameter / H
    p["taper"] = round(draw(rng, preset, 0.62, 0.5, 0.75), 3)
    p["stripes"] = draw_int(rng, preset, 4, 2, 6)
    p["gw"] = draw(rng, preset, 1.1, 0.9, 1.5)                 # gallery overhang beyond the tower top
    p["dome"] = False if plain else chance(rng, 0.45)
    p["hut"] = False if plain else chance(rng, 0.3 if hard else 0.5)
    p["win_rows"] = draw_int(rng, preset, 2, 1, 3)
    p["win_n"] = 4 if plain else int(rng.choice([2, 4, 4, 6]))
    p["lantern"] = draw(rng, preset, 0.1, 0.08, 0.13)          # lantern height / H
    p["rail2"] = True if plain else chance(rng, 0.7)
    j = 0.0 if plain else 0.07
    c = {"stripe_a": jitter_colour(rng, pick(rng, STRIPE_A), j), "stripe_b": jitter_colour(rng, pick(rng, STRIPE_B), j),
         "steel": jitter_colour(rng, pick(rng, STEELS), j), "roof": jitter_colour(rng, pick(rng, ROOFS), j),
         "accent": jitter_colour(rng, pick(rng, ACCENTS), j), "glass": jitter_colour(rng, pick(rng, GLASS), j)}
    p["colours"] = c
    return p


def _torus(name, parent, colour, z, r, th, seg, m, attach):
    return PartSpec(name, "ring", parent, colour,
                    {"type": "torus", "segments": seg, "minor_segments": m, "thickness": round(th / (2 * r + th), 5),
                     "size": [round(2 * r + th, 4), round(2 * r + th, 4), round(th, 4)]},
                    attach=attach, world=T(0, 0, z - th / 2))


def _blueprint(p, budget, lv):
    H = p["H"]
    c = p["colours"]
    Db = p["dr"] * H
    Dt0 = Db * p["taper"]
    hp = max(0.4, 0.025 * H)                                    # plinth
    Ht = 0.7 * H                                                # tower height (above the plinth top)
    Hl = p["lantern"] * H
    diag = float(np.hypot(Db + 3.0, H))
    f = feature_floor(diag)
    n = lv["seg"]
    bp = Blueprint(KIND, budget, c)
    Dp = Db + 0.8
    bp.add(PartSpec("plinth", "plinth", None, "steel", {"type": "cyl", "segments": n, "size": [round(Dp, 4), round(Dp, 4), round(hp - 0.05, 4)]},
                    attach="ground", world=T(0, 0, 0.05)))

    # stripe sections, stacked; diameters chained so each top equals the next bottom
    S = p["stripes"]
    hs = Ht / S
    d = [round(Db, 4)]
    tops = []
    parent = "plinth"
    for i in range(S):
        zt = (i + 1) * hs
        target = Db + (Dt0 - Db) * zt / Ht
        fac = round(target / d[i], 4)
        top = round(d[i] * fac, 4)
        tops.append(top)
        d.append(round(top + 0.06, 4))                # a 3 cm ledge: the next section starts a little wider
        det = [("taper", {"axis": "z", "factor": fac})] + loopcuts("z", lv["tcut"])
        bp.add(PartSpec(f"sec_{i}", "tower", parent, "stripe_a" if i % 2 == 0 else "stripe_b",
                        {"type": "cyl", "segments": n, "size": [d[i], d[i], round(hs, 4)]}, attach="stack",
                        details=det, world=T(0, 0, hp + i * hs)))
        parent = f"sec_{i}"
    Dtop = tops[-1]
    ztop = hp + Ht
    eps = float(np.degrees(np.arctan((Db - Dt0) / 2 / Ht)))

    def Dz(z):                                                  # tower diameter at height z above the plinth top
        return Db + (Dt0 - Db) * z / Ht

    # windows: one radial row in each of `win_rows` sections (sunk into the leaning wall, tilted with it)
    ww, wh = max(0.36, 0.03 * H), min(max(0.6, 0.045 * H), 0.55 * hs)
    proud = max(0.09, f)
    wbv = [bevel("all", min(0.25 * ww, 0.5 * proud), 1)] if lv["wb"] and ww > 6 * f else []
    zlo = (3.3 - hp) if p["hut"] else 0.5                        # above the hut roof, below the cornice
    zhi = Ht - 0.85 - wh
    nrow = min(p["win_rows"], max(1, int((zhi - zlo) // (wh + 0.5))))
    if zhi < zlo:
        nrow = 0
    for r in range(nrow):
        zc = zlo + (zhi - zlo) * (r + 0.5) / nrow
        i = min(S - 1, int((zc + wh / 2) // hs))
        ywin = -Dz(zc) / 2 - 0.5 * proud
        bp.add(PartSpec(f"windows_{r}", "window", f"sec_{i}", "glass",
                        {"type": "box", "size": [round(ww, 4), round(2.4 * proud, 4), round(wh, 4)]},
                        attach="wall_face_sunk", details=list(wbv), pre=T(0, ywin, hp + zc) @ R(-eps, 0, 0),
                        arrays=[{"mode": "radial", "count": p["win_n"], "axis": "z", "angle": 360}], world=np.eye(4)))

    # cornice (two stacked discs), gallery deck, railing
    gw = p["gw"]
    Dg = Dtop + 2 * gw
    bp.add(PartSpec("cornice_a", "cornice", f"sec_{S - 1}", "steel", {"type": "cyl", "segments": n, "size": [round(Dtop + 0.35, 4), round(Dtop + 0.35, 4), 0.3]},
                    attach="under_deck", world=T(0, 0, ztop - 0.7)))
    bp.add(PartSpec("cornice_b", "cornice", "cornice_a", "steel", {"type": "cyl", "segments": n, "size": [round(Dtop + 0.9, 4), round(Dtop + 0.9, 4), 0.3]},
                    attach="under_deck", world=T(0, 0, ztop - 0.4)))
    td = 0.25
    bp.add(PartSpec("deck", "deck", "cornice_b", "steel", {"type": "cyl", "segments": n, "size": [round(Dg, 4), round(Dg, 4), td]},
                    attach="on_cornice", world=T(0, 0, ztop - 0.1)))
    zd = ztop - 0.1 + td
    Rr = Dg / 2 - 0.12
    pwid = max(0.09, 2.0 * f)
    pdet = loopcuts("z", 2) if lv["pb"] else []
    bp.add(PartSpec("posts", "railing_post", "deck", "steel", {"type": "box", "size": [round(pwid, 4), round(pwid, 4), 1.1]},
                    attach="deck_rim", details=pdet, pre=T(Rr, 0, zd - 0.05),
                    arrays=[{"mode": "radial", "count": lv["posts"], "axis": "z", "angle": 360}], world=np.eye(4)))
    th = max(0.07, 1.5 * f)
    bp.add(_torus("handrail", "posts", "accent", zd + 0.93, Rr, th, lv["rseg"], 4, "through_posts"))
    if p["rail2"]:
        bp.add(_torus("midrail", "posts", "accent", zd + 0.5, Rr, th * 0.8, lv["rseg"], 4, "through_posts"))

    # lantern room
    Dl = max(1.6, 0.62 * Dtop)
    bp.add(PartSpec("lantern_base", "lantern_base", "deck", "steel", {"type": "cyl", "segments": n, "size": [round(Dl + 0.5, 4), round(Dl + 0.5, 4), 0.3]},
                    attach="on_deck", world=T(0, 0, zd)))
    zg = zd + 0.3
    bp.add(PartSpec("glass", "lantern_glass", "lantern_base", "glass", {"type": "cyl", "segments": max(12, n), "size": [round(Dl, 4), round(Dl, 4), round(Hl, 4)]},
                    attach="on_base", world=T(0, 0, zg)))
    md = min(max(0.1, 2.0 * f), 0.6 * float(np.pi) * Dl / lv["mull"])
    mdet = loopcuts("z", 2) if lv["pb"] else []
    bp.add(PartSpec("mullions", "mullion", "glass", "steel", {"type": "box", "size": [round(md, 4), round(md, 4), round(Hl + 0.1, 4)]},
                    attach="on_glass", details=mdet, pre=T(Dl / 2 + 0.01, 0, zg - 0.05),
                    arrays=[{"mode": "radial", "count": lv["mull"], "axis": "z", "angle": 360}], world=np.eye(4)))
    bp.add(PartSpec("lantern_top", "lantern_top", "glass", "steel", {"type": "cyl", "segments": n, "size": [round(Dl + 0.3, 4), round(Dl + 0.3, 4), 0.2]},
                    attach="on_glass", world=T(0, 0, zg + Hl)))
    zc = zg + Hl + 0.2
    Dc = Dl + 0.7
    if not p["dome"]:
        hc = 0.75 * Dc
        bp.add(PartSpec("cap", "cap", "lantern_top", "roof", {"type": "cone", "segments": n, "size": [round(Dc, 4), round(Dc, 4), round(hc, 4)]},
                        attach="on_ring", details=loopcuts("z", max(0, lv["tcut"] // 2)), world=T(0, 0, zc)))
        zapex = zc + hc
    else:
        hd = 0.3 * Dc
        bp.add(PartSpec("cap_drum", "cap", "lantern_top", "roof", {"type": "cyl", "segments": n, "size": [round(Dc, 4), round(Dc, 4), round(hd, 4)]},
                        attach="on_ring", world=T(0, 0, zc)))
        ds = 0.96 * Dc
        bp.add(PartSpec("cap", "cap", "cap_drum", "roof", {"type": "uvsphere", "segments": max(12, n), "rings": lv["rings"],
                                                            "size": [round(ds, 4), round(ds, 4), round(0.55 * Dc, 4)]},
                        attach="on_drum", world=T(0, 0, zc + hd - 0.275 * Dc)))
        zapex = zc + hd + 0.275 * Dc
    fd, fh = max(0.12, 0.05 * Dc), max(0.5, 0.2 * Dc)
    bp.add(PartSpec("finial", "finial", "cap", "accent", {"type": "cyl", "segments": 8, "size": [round(fd, 4), round(fd, 4), round(fh, 4)]},
                    attach="apex_sunk", world=T(0, 0, zapex - 0.3 * fh)))

    # keeper's hut at the base (breaks the symmetry; optional)
    if p["hut"]:
        hw, hd, hh = max(2.4, 0.5 * Db), max(2.0, 0.42 * Db), 2.3
        yh = -(Db / 2 + hd / 2 - 0.35)
        bp.add(PartSpec("hut", "hut", "plinth", "stripe_a", {"type": "box", "size": [round(hw, 4), round(hd, 4), hh]},
                        attach="on_plinth", world=T(0, yh, 0.0)))
        rs = hd / 2 + 0.25
        bp.add(PartSpec("hut_roof", "roof", "hut", "roof", {"type": "wedge", "size": [round(hw + 0.5, 4), round(rs, 4), 0.9]},
                        attach="top_face", pre=T(0, -rs / 2, 0), mirror_ops=["y"], world=T(0, yh, hh)))
        bp.add(PartSpec("hut_door", "door", "hut", "accent", {"type": "box", "size": [0.9, 0.2, 1.9]},
                        attach="wall_face_sunk", world=T(0, yh - hd / 2, 0.04)))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    return finish(KIND, BUDGETS, _params, _blueprint, LEVELS, START, rng, budget, preset, cfg)
