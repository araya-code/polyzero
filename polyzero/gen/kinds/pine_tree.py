"""pine_tree (nature): a tapered trunk carrying 2-6 stacked cone tiers (each tier the child of the one below,
so the tree is a chain: trunk -> tier_0 -> tier_1 -> ...), an optional snow cap, an optional topper and optional
ornament rings (radial arrays). 1-12 m tall. Near-axisymmetric; small z twists between tiers keep it organic.

Flush rule: each tier's base disc sits inside the tier below (cut by its slanted wall, never in one plane with
another face); the trunk top is buried in tier_0; the snow cap is a cone of a different slope.
"""
import numpy as np

from ..grammar import (Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, fit_budget,
                       jitter_colour, snap, snap_angle)

KIND = "pine_tree"
FAMILY = "nature"
BUDGETS = ("tiny", "small")
TAGS = ("axisym", "hierarchy")

BASE = {"trunk": "#6B4226", "green": "#2E6B3A", "green2": "#3F8A4A", "snow": "#F2F4F7", "gold": "#F2C14E",
        "red": "#C0392B"}

LEVELS = [
    {"seg": 5, "trunk_seg": 5, "cuts": 0, "trunk_cuts": 0, "orn_sub": 1, "rim": False},
    {"seg": 6, "trunk_seg": 6, "cuts": 0, "trunk_cuts": 0, "orn_sub": 1, "rim": False},
    {"seg": 8, "trunk_seg": 6, "cuts": 0, "trunk_cuts": 1, "orn_sub": 1, "rim": False},
    {"seg": 10, "trunk_seg": 8, "cuts": 1, "trunk_cuts": 1, "orn_sub": 1, "rim": True},
    {"seg": 12, "trunk_seg": 8, "cuts": 1, "trunk_cuts": 2, "orn_sub": 1, "rim": True},
    {"seg": 16, "trunk_seg": 10, "cuts": 1, "trunk_cuts": 3, "orn_sub": 1, "rim": True},
    {"seg": 16, "trunk_seg": 12, "cuts": 2, "trunk_cuts": 3, "orn_sub": 1, "rim": True},
    {"seg": 16, "trunk_seg": 12, "cuts": 3, "trunk_cuts": 4, "orn_sub": 2, "rim": True},
    {"seg": 16, "trunk_seg": 16, "cuts": 4, "trunk_cuts": 5, "orn_sub": 2, "rim": True},
    {"seg": 16, "trunk_seg": 16, "cuts": 6, "trunk_cuts": 6, "orn_sub": 2, "rim": True},
]
START = {"tiny": 1, "small": 4}


def _params(rng, budget, preset):
    p = {}
    p["H"] = snap(draw(rng, preset, 4.0, 1.0, 12.0))
    p["tiers"] = draw_int(rng, preset, 3, 2, 6)
    p["slender"] = draw(rng, preset, 0.42, 0.3, 0.6)           # base diameter / height
    p["trunk_h"] = draw(rng, preset, 0.22, 0.12, 0.3)          # share of height
    p["trunk_d"] = draw(rng, preset, 0.16, 0.1, 0.24)          # share of base diameter
    p["trunk_taper"] = round(draw(rng, preset, 0.7, 0.5, 0.9), 2)
    p["overlap"] = draw(rng, preset, 0.45, 0.35, 0.55)
    p["shrink"] = draw(rng, preset, 0.75, 0.65, 0.85)
    p["twist"] = preset != "plain" and chance(rng, 0.6)
    p["twists"] = [snap_angle(float(rng.uniform(0, 30)), 7.5) for _ in range(6)]
    p["snow"] = preset != "plain" and chance(rng, 0.35 if preset == "varied" else 0.5)
    p["topper"] = preset == "hard" or (preset == "varied" and chance(rng, 0.4))
    p["topper_style"] = "star" if chance(rng, 0.5) else "cone"
    p["ornaments"] = preset == "hard" or (preset == "varied" and chance(rng, 0.3))
    p["orn_count"] = int(rng.integers(4, 9))
    p["orn_tiers"] = int(rng.integers(1, 3))
    colours = {k: jitter_colour(rng, v, 0.0 if preset == "plain" else 0.1) for k, v in BASE.items()}
    p["two_greens"] = preset == "plain" or chance(rng, 0.6)
    if not p["two_greens"]:
        colours["green2"] = colours["green"]
    if 2 + p["two_greens"] + p["snow"] + (p["topper"] or p["ornaments"]) < 3:
        p["topper"] = True       # three flat colours at least: the gold topper comes along
    p["colours"] = colours
    return p


def _blueprint(p, budget, lv):
    H, k = p["H"], p["tiers"]
    D = p["slender"] * H
    diag = float(np.linalg.norm([D, D, H]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])

    th = p["trunk_h"] * H
    td = snap(max(p["trunk_d"] * D, 3 * f), 0.005)
    # tiers: heights h_i with base radii r_i shrinking; tier i+1 starts at (1 - overlap) of tier i
    ov, sh = p["overlap"], p["shrink"]
    weights = np.array([sh ** i for i in range(k)])
    rise = np.concatenate([(1 - ov) * weights[:-1], weights[-1:]])
    canopy = H - th * 0.75                                     # tier_0 base sits at 0.75 of the trunk
    h = np.array([snap(v, 0.005) for v in canopy / rise.sum() * weights])
    z = np.array([snap(v, 0.005) for v in th * 0.75 + np.concatenate([[0.0], np.cumsum((1 - ov) * h[:-1])])])
    r = D / 2 * weights
    for i in range(1, k):            # a tier's base must stick out of the tier below where it starts
        r_below = r[i - 1] * (1 - (z[i] - z[i - 1]) / h[i - 1])
        r[i] = max(r[i], r_below * 1.25 + 2 * f)
    r = np.array([snap(v, 0.005) for v in r])

    trunk_d = [("taper", {"axis": "z", "factor": p["trunk_taper"]})]
    trunk_d += [("loopcut", {"axis": "z", "position": round((j + 1) / (lv["trunk_cuts"] + 1), 4)})
                for j in range(lv["trunk_cuts"])]
    bp.add(PartSpec("trunk", "trunk", None, "trunk",
                    {"type": "cyl", "segments": lv["trunk_seg"], "size": [td, td, snap(th, 0.01)]},
                    attach="ground", details=trunk_d, world=np.eye(4)))

    parent = "trunk"
    for i in range(k):
        name = f"tier_{i}"
        dets = []
        if lv["rim"]:
            # the base disc pushed down a little inside an inset ring: a drooping underside
            dets.append(("extrude", {"faces": "bottom", "distance": round(max(f, 0.04 * h[i]), 4),
                                     "inset": round(max(f, 0.1 * r[i]), 4)}))
        # loopcuts only where the wall is in the open (below the next tier / the snow cap): no buried bands
        top_free = (1 - ov) if i < k - 1 else (0.5 if p["snow"] else 0.85)
        for j in range(lv["cuts"]):
            dets.append(("loopcut", {"axis": "z", "position": round(top_free * (j + 1) / (lv["cuts"] + 1), 4)}))
        rot = R(0, 0, p["twists"][i]) if p["twist"] and i > 0 else np.eye(4)
        bp.add(PartSpec(name, "foliage", parent, "green" if i % 2 == 0 else "green2",
                        {"type": "cone", "segments": lv["seg"], "size": [2 * r[i], 2 * r[i], h[i]]},
                        attach="stack_in_parent", details=dets, world=T(0, 0, z[i]) @ rot))
        parent = name

    top = f"tier_{k - 1}"
    zt = z[k - 1] + h[k - 1]
    if p["snow"]:
        # snow cap on the top tier: a flatter cone over its apex, base disc inside the tier
        hs = snap(0.42 * h[k - 1], 0.005)
        rs = snap(0.42 * r[k - 1] * 1.12, 0.005)
        bp.add(PartSpec("snow", "snow", top, "snow",
                        {"type": "cone", "segments": lv["seg"], "size": [2 * rs, 2 * rs, hs]},
                        attach="cap_on_tier", world=T(0, 0, zt - 0.94 * hs)))
        zt = zt + 0.06 * hs
    if p["topper"]:
        ts = snap(max(0.07 * H, 4 * f), 0.005)
        if p["topper_style"] == "star":
            bp.add(PartSpec("topper", "ornament", top, "gold", {"type": "icosphere", "subdiv": 1, "size": [ts, ts, ts]},
                            attach="apex", world=T(0, 0, zt - 0.4 * ts)))
        else:
            bp.add(PartSpec("topper", "ornament", top, "gold",
                            {"type": "cone", "segments": 4, "size": [ts, ts, snap(1.4 * ts, 0.005)]},
                            attach="apex", world=T(0, 0, zt - 0.3 * ts) @ R(0, 0, 45)))
    if p["ornaments"]:
        # one bauble per wall ridge (count divides the tier's segments), centred just inside the ridge line
        n = lv["seg"]
        count = n if n <= 8 else n // 2
        ods = snap(max(0.05 * D if budget != "tiny" else 0.07 * D, 4 * f), 0.005)
        orn_prim = ({"type": "icosphere", "subdiv": lv["orn_sub"], "size": [ods, ods, ods]} if budget != "tiny"
                    else {"type": "uvsphere", "segments": 6, "rings": 3, "size": [ods, ods, ods]})
        for j in range(min(p["orn_tiers"] if budget != "tiny" else 1, k)):
            i = min(2 * j, k - 1)
            zo = z[i] + 0.25 * h[i]
            ro = r[i] * (1 - 0.25) + 0.2 * ods    # centre just outside the ridge: most of the bauble shows
            twist = p["twists"][i] if p["twist"] and i > 0 else 0.0
            ridge = -90 - 180 / n + twist
            bp.add(PartSpec(f"ornaments_{i}", "ornament", f"tier_{i}", "red",
                            orn_prim,
                            attach="on_cone_ridge", pre=T(ro, 0, -ods / 2),
                            arrays=[{"mode": "radial", "count": count, "axis": "z", "angle": 360}],
                            world=T(0, 0, zo) @ R(0, 0, ridge)))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
