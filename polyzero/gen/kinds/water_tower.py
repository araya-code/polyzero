"""water_tower (buildings_structures): a cylindrical (8/12/16-sided) or spherical tank with a cone / dome-cap roof on
3-6 legs (straight or splayed 0-20 deg) with X cross-bracing between the legs, ring beams (hoops) at the bay boundaries,
an optional service platform with a railing, an optional ladder on one leg. 6-20 m tall.

Tree: pads -> legs -> (hoops_j, braces_a_j, braces_b_j, rails -> rungs, platform -> (posts -> handrail), tank -> (bands,
roof -> finial)).
Flush rules: the two brace families have different sections and cross each other; the ladder rails stand proud of the
leg side by 4 cm (never in its plane) and are sunk 3 cm into it; the rungs are shallower than the rails; hoops are tori
whose tube axis runs through the leg axes; the platform sits under the tank (stacked contact, opposite facings).
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, jitter_colour, snap
from ..parts_buildings_a import aim, bevel, finish, loopcuts, pick

KIND = "water_tower"
FAMILY = "buildings_structures"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "thin", "axisym", "open_frame", "hierarchy")

TANKS = ["#C9CED3", "#B8C4CC", "#D8D2C4", "#9FB0A8", "#C7A98B"]
ROOFS = ["#5C6B73", "#7A3B2E", "#4A3B33", "#6E7F57"]
STEELS = ["#4D5359", "#5F5A52", "#3F4A52", "#6B6F73"]
ACCENTS = ["#C0392B", "#D9A441", "#2E6F95"]

# level of detail: tank segments, tank loopcuts, torus segments / minor segments, leg loopcuts / bevel segments,
# brace loopcuts / bevel segments, roof loopcuts, rung bevel, railing posts, sphere rings
LEVELS = [
    {"seg": 8, "tcut": 0, "rseg": 12, "rm": 4, "lcut": 0, "lbev": 0, "bcut": 0, "bbev": 0, "rcut": 0, "rb": 0, "posts": 8, "rings": 6},
    {"seg": 8, "tcut": 1, "rseg": 12, "rm": 4, "lcut": 1, "lbev": 0, "bcut": 0, "bbev": 0, "rcut": 0, "rb": 0, "posts": 10, "rings": 6},
    {"seg": 12, "tcut": 1, "rseg": 16, "rm": 4, "lcut": 2, "lbev": 0, "bcut": 1, "bbev": 0, "rcut": 1, "rb": 0, "posts": 12, "rings": 8},
    {"seg": 12, "tcut": 2, "rseg": 16, "rm": 4, "lcut": 3, "lbev": 0, "bcut": 2, "bbev": 0, "rcut": 1, "rb": 0, "posts": 12, "rings": 8},
    {"seg": 12, "tcut": 3, "rseg": 16, "rm": 6, "lcut": 4, "lbev": 1, "bcut": 2, "bbev": 0, "rcut": 2, "rb": 0, "posts": 16, "rings": 8},
    {"seg": 16, "tcut": 3, "rseg": 16, "rm": 6, "lcut": 5, "lbev": 1, "bcut": 3, "bbev": 1, "rcut": 2, "rb": 0, "posts": 16, "rings": 10},
    {"seg": 16, "tcut": 4, "rseg": 16, "rm": 6, "lcut": 6, "lbev": 1, "bcut": 4, "bbev": 1, "rcut": 3, "rb": 1, "posts": 20, "rings": 10},
    {"seg": 16, "tcut": 5, "rseg": 16, "rm": 8, "lcut": 8, "lbev": 1, "bcut": 5, "bbev": 1, "rcut": 3, "rb": 1, "posts": 24, "rings": 12},
    {"seg": 16, "tcut": 6, "rseg": 16, "rm": 8, "lcut": 10, "lbev": 2, "bcut": 6, "bbev": 1, "rcut": 4, "rb": 1, "posts": 24, "rings": 12},
    {"seg": 16, "tcut": 8, "rseg": 16, "rm": 8, "lcut": 12, "lbev": 2, "bcut": 8, "bbev": 2, "rcut": 5, "rb": 1, "posts": 28, "rings": 14},
]
START = {"small": 1, "medium": 5}


def _params(rng, budget, preset):
    p = {}
    plain, hard = preset == "plain", preset == "hard"
    p["H"] = snap(draw(rng, preset, 12.0, 6.0, 20.0))
    p["sphere"] = False if plain else chance(rng, 0.35)
    p["tdr"] = draw(rng, preset, 0.31, 0.26, 0.38)             # tank diameter / H
    p["tank_h"] = draw(rng, preset, 0.75, 0.55, 1.0)           # tank height / tank diameter (cylinder)
    p["legs"] = 4 if plain else int(rng.choice([3, 4, 5, 6]))
    p["splay"] = 10.0 if plain else (0.0 if (not hard and chance(rng, 0.2)) else snap(float(rng.uniform(5.0, 20.0)), 0.5))
    p["leg_frac"] = draw(rng, preset, 0.58, 0.5, 0.64)         # leg height / H
    p["bays"] = 1 if plain else draw_int(rng, preset, 1, 1, 3 if budget == "medium" else 2)
    p["ladder"] = True if plain else chance(rng, 0.6)
    p["platform"] = True if plain else chance(rng, 0.8)
    p["bands"] = draw_int(rng, preset, 1, 0, 2)
    tank, roof, steel, acc = pick(rng, TANKS), pick(rng, ROOFS), pick(rng, STEELS), pick(rng, ACCENTS)
    j = 0.0 if plain else 0.07
    c = {"tank": jitter_colour(rng, tank, j), "roof": jitter_colour(rng, roof, j), "steel": jitter_colour(rng, steel, j),
         "accent": jitter_colour(rng, acc, j)}
    c["brace"] = jitter_colour(rng, "#7A4A2E" if rng.random() < 0.5 else "#5A5F63", j)
    p["colours"] = c
    return p


def _frame(p0, p1):
    """Pose with origin p0, z axis towards p1, x axis = world y (the tangent of a leg at azimuth 0), and the length."""
    d = np.asarray(p1, float) - np.asarray(p0, float)
    length = float(np.linalg.norm(d))
    z = d / length
    x = np.array([0.0, 1.0, 0.0])
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, p0
    return m, length, z, -y            # -y points outwards (away from the tower axis)


def _blueprint(p, budget, lv):
    H, N = p["H"], p["legs"]
    sphere = p["sphere"]
    c = p["colours"]
    Dt = p["tdr"] * H
    Rt = Dt / 2
    Ht = Dt if sphere else p["tank_h"] * Dt
    hroof = (0.2 if sphere else 0.3) * Dt
    Hl = p["leg_frac"] * H
    platform = p["platform"] and not sphere
    tz = max(0.14, 0.012 * H)                                    # tube of the hoops / bands
    diag = float(np.hypot(Dt + 2.0, H))
    f = feature_floor(diag)
    lw = max(0.3, 0.024 * H, 3 * f)
    ph = max(0.25, 0.02 * H)                                     # pad height
    n = lv["seg"]
    theta = 360.0 / N

    # ---- legs: axis from the foot (Rf, z0) to the top (rl, z_top)
    if sphere:
        rl = 0.5 * Rt
        zs = Hl + Rt - float(np.sqrt(Rt * Rt - rl * rl))               # sphere surface above the leg
        z_top = zs + 0.25 * Rt
    elif platform:
        rl = 0.78 * Rt
        z_top = Hl - 0.05
    else:
        rl = 0.78 * Rt
        z_top = Hl + 0.3
    z0 = 0.6 * ph
    Hlen = z_top - z0
    Rf = rl + Hlen * float(np.tan(np.radians(p["splay"])))

    def r_at(z):
        return rl + (z_top - z) / Hlen * (Rf - rl)

    bp = Blueprint(KIND, budget, c)
    chord_f = 2.0 * Rf * float(np.sin(np.pi / N))
    pw = min(3.2 * lw, 0.7 * chord_f)
    bp.add(PartSpec("pads", "foot", None, "steel", {"type": "box", "size": [round(pw, 4), round(pw, 4), round(ph, 4)]},
                    attach="ground", pre=T(Rf, 0, 0), arrays=[{"mode": "radial", "count": N, "axis": "z", "angle": 360}],
                    world=np.eye(4)))
    pose, length = aim([Rf, 0.0, z0], [rl, 0.0, z_top])
    ld = loopcuts("z", lv["lcut"])
    if lv["lbev"]:
        ld = ld + [bevel("all", min(0.18 * lw, 0.05), lv["lbev"])]
    bp.add(PartSpec("legs", "leg", "pads", "steel", {"type": "box", "size": [round(lw, 4), round(lw, 4), round(length, 4)]},
                    attach="stand_on_pad", details=ld, pre=pose,
                    arrays=[{"mode": "radial", "count": N, "axis": "z", "angle": 360}], world=np.eye(4)))

    # ---- bays: hoops at the boundaries, X braces inside
    bays = p["bays"]
    zl, zh = 0.24 * Hl + ph, 0.9 * (z_top - 0.4)
    bounds = [zl + (zh - zl) * j / bays for j in range(bays + 1)]
    for j, zb in enumerate(bounds):
        rr = r_at(zb)
        bp.add(PartSpec(f"hoop_{j}", "ring_beam", "legs", "steel",
                        {"type": "torus", "segments": lv["rseg"], "minor_segments": lv["rm"],
                         "thickness": round(tz / (2 * rr + tz), 5), "size": [round(2 * rr + tz, 4), round(2 * rr + tz, 4), round(tz, 4)]},
                        attach="through_legs", world=T(0, 0, zb - tz / 2)))
    ang = np.radians(theta)
    ba = max(0.1, 0.5 * lw)
    bb = max(0.08, 0.38 * lw)
    for j in range(bays):
        z_a, z_b = bounds[j], bounds[j + 1]
        ra, rb_ = r_at(z_a), r_at(z_b)
        A_lo = np.array([ra, 0.0, z_a])
        A_hi = np.array([rb_, 0.0, z_b])
        B_lo = np.array([ra * np.cos(ang), ra * np.sin(ang), z_a])
        B_hi = np.array([rb_ * np.cos(ang), rb_ * np.sin(ang), z_b])
        for tag, (p0, p1), w in (("a", (A_lo, B_hi), ba), ("b", (A_hi, B_lo), bb)):
            pose, ln = aim(p0, p1)
            bd = [] if not lv["bcut"] else loopcuts("z", lv["bcut"])
            if lv["bbev"]:
                bd = bd + [bevel("all", min(0.15 * w, 0.03), lv["bbev"])]
            bp.add(PartSpec(f"braces_{tag}_{j}", "brace", "legs", "brace",
                            {"type": "box", "size": [round(w, 4), round(0.9 * w, 4), round(ln, 4)]},
                            attach="between_legs", details=bd, pre=pose,
                            arrays=[{"mode": "radial", "count": N, "axis": "z", "angle": 360}], world=np.eye(4)))

    # ---- ladder on leg 0
    if p["ladder"]:
        Qa = np.array([Rf, 0.0, z0]) + (np.array([rl, 0.0, z_top]) - np.array([Rf, 0.0, z0])) * (0.1 * ph / Hlen)
        z_start = ph + 0.14
        t0 = (z_start - z0) / Hlen
        t1 = (z_top - 0.85 - z0) / Hlen
        P0 = np.array([Rf, 0.0, z0]) + (np.array([rl, 0.0, z_top]) - np.array([Rf, 0.0, z0])) * t0
        P1 = np.array([Rf, 0.0, z0]) + (np.array([rl, 0.0, z_top]) - np.array([Rf, 0.0, z0])) * t1
        mf, Lr, u, outv = _frame(P0, P1)
        rw = max(0.08, 2.0 * f)
        dr = max(0.12, 3.0 * f)
        xo = lw / 2 - rw / 2 + 0.04
        ro = lw / 2 + dr / 2 - 0.03
        rd = []
        if lv["rb"]:
            rd = [bevel("all", min(0.2 * rw, 0.02), 1)]
        bp.add(PartSpec("rails", "ladder_rail", "legs", "accent", {"type": "box", "size": [round(rw, 4), round(dr, 4), round(Lr, 4)]},
                        attach="beside_leg", details=list(rd), pre=mf @ T(xo, -ro, 0), mirror_ops=["y"], world=np.eye(4)))
        rh = max(0.07, 1.4 * f)
        rdp = 0.6 * dr
        pitch = max(0.3, 2.2 * rh)
        nr = int(max(2, min(31, (Lr - 0.3) // pitch)))
        step = u * pitch
        bp.add(PartSpec("rungs", "ladder_rung", "rails", "accent",
                        {"type": "box", "size": [round(2 * xo - 0.04, 4), round(rdp, 4), round(rh, 4)]},
                        attach="between_rails", pre=mf @ T(0, -ro, 0.15),
                        arrays=[{"mode": "linear", "count": nr, "offset": [round(float(v), 4) for v in step]}], world=np.eye(4)))

    # ---- platform (cylinder tanks) and the tank
    pt = 0.2
    if platform:
        Rp = Rt + 0.7
        bp.add(PartSpec("platform", "platform", "legs", "steel", {"type": "cyl", "segments": n, "size": [round(2 * Rp, 4), round(2 * Rp, 4), pt]},
                        attach="on_leg_tops", world=T(0, 0, Hl - pt)))
        parent_tank = "platform"
    else:
        parent_tank = "legs"
    if sphere:
        bp.add(PartSpec("tank", "tank", parent_tank, "tank",
                        {"type": "uvsphere", "segments": max(12, n), "rings": lv["rings"], "size": [round(Dt, 4), round(Dt, 4), round(Dt, 4)]},
                        attach="on_leg_tops", world=T(0, 0, Hl)))
    else:
        bp.add(PartSpec("tank", "tank", parent_tank, "tank", {"type": "cyl", "segments": n, "size": [round(Dt, 4), round(Dt, 4), round(Ht, 4)]},
                        attach="on_platform", details=loopcuts("z", lv["tcut"]), world=T(0, 0, Hl)))
    # bands on the tank wall (thin hoops, accent colour)
    if p["bands"] and not sphere:
        zbands = [Hl + Ht * (0.5 if p["bands"] == 1 else (0.3, 0.7)[i]) for i in range(p["bands"])]
        for i, zb in enumerate(zbands):
            rb2 = Rt * 1.0
            bp.add(PartSpec(f"band_{i}", "band", "tank", "accent",
                            {"type": "torus", "segments": max(16, lv["rseg"]), "minor_segments": lv["rm"],
                             "thickness": round(tz / (2 * rb2 + tz), 5), "size": [round(2 * rb2 + tz, 4), round(2 * rb2 + tz, 4), round(tz, 4)]},
                            attach="wrap_wall", world=T(0, 0, zb - tz / 2)))
    if sphere:
        bp.add(PartSpec("band_0", "band", "tank", "accent",
                        {"type": "torus", "segments": max(16, lv["rseg"]), "minor_segments": lv["rm"],
                         "thickness": round(tz / (1.94 * Rt + tz), 5), "size": [round(1.94 * Rt + tz, 4), round(1.94 * Rt + tz, 4), round(tz, 4)]},
                        attach="wrap_wall", world=T(0, 0, Hl + Rt - tz / 2)))
        cb = 0.4 * Dt
        bp.add(PartSpec("roof", "roof", "tank", "roof", {"type": "cone", "segments": max(12, n), "size": [round(cb, 4), round(cb, 4), round(hroof + 0.1 * Dt, 4)]},
                        attach="cap_sunk", details=loopcuts("z", lv["rcut"]), world=T(0, 0, Hl + Dt - 0.1 * Dt)))
        ztop = Hl + Dt + hroof
    else:
        Dr = Dt + 0.5
        bp.add(PartSpec("roof", "roof", "tank", "roof", {"type": "cone", "segments": n, "size": [round(Dr, 4), round(Dr, 4), round(hroof, 4)]},
                        attach="top_face", details=loopcuts("z", lv["rcut"]), world=T(0, 0, Hl + Ht)))
        ztop = Hl + Ht + hroof
    fd = max(0.1, 0.06 * Dt)
    fh = max(0.4, 0.14 * Dt)
    bp.add(PartSpec("finial", "finial", "roof", "accent", {"type": "cyl", "segments": 8, "size": [round(fd, 4), round(fd, 4), round(fh, 4)]},
                    attach="apex_sunk", world=T(0, 0, ztop - 0.35 * fh)))

    # ---- railing around the platform: radial posts and a hoop through their tops
    if platform:
        Rr = Rp - 0.12
        ph_post = 1.05
        pwid = max(0.09, 2.0 * f)
        k = lv["posts"]
        bp.add(PartSpec("posts", "railing_post", "platform", "steel",
                        {"type": "box", "size": [round(pwid, 4), round(pwid, 4), ph_post]}, attach="platform_rim",
                        pre=T(Rr, 0, Hl - 0.05), arrays=[{"mode": "radial", "count": k, "axis": "z", "angle": 360}], world=np.eye(4)))
        th = max(0.07, 1.5 * f)
        bp.add(PartSpec("handrail", "handrail", "posts", "accent",
                        {"type": "torus", "segments": max(16, lv["rseg"]), "minor_segments": 4,
                         "thickness": round(th / (2 * Rr + th), 5), "size": [round(2 * Rr + th, 4), round(2 * Rr + th, 4), round(th, 4)]},
                        attach="through_posts", world=T(0, 0, Hl + 0.9)))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    return finish(KIND, BUDGETS, _params, _blueprint, LEVELS, START, rng, budget, preset, cfg)
