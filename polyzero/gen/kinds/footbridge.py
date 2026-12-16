"""footbridge (buildings_structures): a deck of plank rows (linear arrays, mirrored about the middle) on two
stringers, optional ramps rising 10-30 degrees at both ends (tilted stringers + planks), trestle legs (straight or
splayed, with a cross bar), handrail posts with two rails and caps, optional end sills. 3-12 m span.

Tree: stringers -> (planks, ramp_stringers -> (ramp_planks -> ramp_posts -> ramp_rails, sills), legs -> crossbars,
planks -> posts -> (rails, caps)).
Flush rule: planks stand on the stringers (stacked: opposite normals); posts overlap the plank ends by 1.5 cm and
rails are thinner than the posts; leg crossbars end inside the legs; caps are wider than the posts.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, jitter_colour, snap
from ..parts_buildings_a import aim, bevel, finish, fitw, loopcuts, pick

KIND = "footbridge"
FAMILY = "buildings_structures"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "thin", "open_frame", "hierarchy")

PLANKS = ["#B98B5A", "#C9A06B", "#A9784A", "#D0B07F"]
WOODS = ["#6B4A2E", "#5A3E28", "#7A5A3A", "#4E4036"]
ACCENTS = ["#C0392B", "#2F6DB5", "#E0B040", "#3A7D5B"]

# level of detail: plank bevel segments, post / stringer bevel, post and rail loopcuts, caps, plank pieces (cuts along y)
LEVELS = [
    {"pb": 0, "sb": 0, "cut": 0, "caps": 0, "pcut": 0, "plcut": 0},
    {"pb": 0, "sb": 0, "cut": 0, "caps": 1, "pcut": 0, "plcut": 0},
    {"pb": 1, "sb": 0, "cut": 0, "caps": 1, "pcut": 0, "plcut": 0},
    {"pb": 1, "sb": 1, "cut": 1, "caps": 1, "pcut": 1, "plcut": 0},
    {"pb": 1, "sb": 1, "cut": 2, "caps": 2, "pcut": 2, "plcut": 0},
    {"pb": 1, "sb": 1, "cut": 4, "caps": 2, "pcut": 3, "plcut": 1},
    {"pb": 1, "sb": 1, "cut": 6, "caps": 2, "pcut": 3, "plcut": 1},
    {"pb": 1, "sb": 1, "cut": 8, "caps": 2, "pcut": 4, "plcut": 2},
    {"pb": 2, "sb": 1, "cut": 8, "caps": 2, "pcut": 4, "plcut": 2},
    {"pb": 2, "sb": 2, "cut": 10, "caps": 2, "pcut": 5, "plcut": 3},
    {"pb": 2, "sb": 2, "cut": 14, "caps": 2, "pcut": 6, "plcut": 4},
    {"pb": 2, "sb": 2, "cut": 20, "caps": 2, "pcut": 8, "plcut": 6},
]
START = {"small": 2, "medium": 8}


def _params(rng, budget, preset):
    p = {}
    plain, hard = preset == "plain", preset == "hard"
    p["S"] = snap(draw(rng, preset, 7.0, 3.0, 12.0), 0.05)
    p["Wd"] = snap(min(draw(rng, preset, 1.5, 1.0, 2.4), max(1.0, 0.42 * p["S"])), 0.05)
    p["ramps"] = True if plain else chance(rng, 0.85 if hard else 0.6)
    p["angle"] = snap(draw(rng, preset, 18.0, 10.0, 30.0), 0.5)
    p["hz"] = snap(draw(rng, preset, 1.2, 0.6, 2.0)) if p["ramps"] else snap(draw(rng, preset, 0.8, 0.45, 1.3))
    p["splay"] = 0.0 if (not plain and chance(rng, 0.3 if not hard else 0.1)) else snap(draw(rng, preset, 12.0, 8.0, 20.0), 0.5)
    p["bt"] = snap(draw(rng, preset, 0.06, 0.05, 0.08), 0.005)
    p["bw"] = snap(draw(rng, preset, 0.17, 0.13, 0.24), 0.005)
    p["gap"] = snap(draw(rng, preset, 0.03, 0.02, 0.05), 0.005)
    p["sw"] = snap(draw(rng, preset, 0.12, 0.09, 0.16), 0.005)
    p["sh"] = snap(draw(rng, preset, 0.18, 0.14, 0.24), 0.005)
    p["pw"] = snap(draw(rng, preset, 0.1, 0.08, 0.14), 0.005)
    p["Hr"] = snap(draw(rng, preset, 1.0, 0.85, 1.15), 0.01)
    p["lw"] = snap(draw(rng, preset, 0.14, 0.11, 0.2), 0.005)
    p["ps"] = snap(draw(rng, preset, 1.6, 1.2, 2.4), 0.05)
    p["pst"] = snap(draw(rng, preset, 1.3, 0.9, 1.9), 0.05)
    p["sills"] = True if plain else chance(rng, 0.6)
    p["caps_on"] = True if plain else chance(rng, 0.7)
    wood, plank, acc = pick(rng, WOODS), pick(rng, PLANKS), pick(rng, ACCENTS)
    j = 0.0 if plain else 0.08
    p["colours"] = {"plank": jitter_colour(rng, plank, j), "wood": jitter_colour(rng, wood, j),
                    "post": jitter_colour(rng, pick(rng, WOODS), j), "accent": jitter_colour(rng, acc, j)}
    if p["colours"]["post"] == p["colours"]["wood"] and not plain:
        p["colours"]["post"] = jitter_colour(rng, "#8A6A4A", 0.05)
    return p


def _geometry(p):
    """Derived dimensions: deck height, ramp angle, flat half length h, ramp run."""
    S, hz, a = p["S"], p["hz"], np.radians(p["angle"])
    if not p["ramps"]:
        return {"hz": hz, "a": 0.0, "Lr": 0.0, "h": S / 2}
    # Span, height and angle must fit together (run <= 0.34 S, angle <= 30 deg): the drawn height and angle are spread
    # over the range this span allows, instead of being cut off at its end
    Lmax, steep = 0.34 * S, np.radians(30.0)
    top = min(2.0, 0.97 * Lmax * np.tan(steep))
    low = min(0.6, 0.7 * top)
    hz = snap(low + (hz - 0.6) / 1.4 * (top - low), 0.01)
    flat = max(np.radians(10.0), np.arctan(hz / Lmax))
    a = flat + (a - np.radians(10.0)) / np.radians(20.0) * (steep - flat)
    Lr = hz / np.tan(a)
    return {"hz": hz, "a": float(a), "Lr": float(Lr), "h": float(S / 2 - Lr)}


def _blueprint(p, budget, lv):
    g = _geometry(p)
    hz, a, Lr, h = g["hz"], g["a"], g["Lr"], g["h"]
    Wd, bt, sw, sh, pw, Hr = p["Wd"], p["bt"], p["sw"], p["sh"], p["pw"], p["Hr"]
    diag = float(np.linalg.norm([p["S"], Wd + 0.6, hz + Hr]))
    f = feature_floor(diag)
    bt = max(bt, 1.6 * f)
    sw, sh, pw = max(sw, 3 * f), max(sh, 3.5 * f), max(pw, 3 * f)
    ys = Wd / 2 - sw / 2 - 0.1
    ztop = hz - bt                                  # stringer top = plank underside
    bp = Blueprint(KIND, budget, p["colours"])

    sd = [bevel("all", min(0.25 * sw, 0.03), lv["sb"])] if lv["sb"] and sw > 5 * f else []
    sd += loopcuts("x", lv["cut"])
    bp.add(PartSpec("stringers", "stringer", None, "wood", {"type": "box", "size": [2 * h + 0.3, sw, sh]},
                    attach="ground", details=sd, mirror_ops=["y"], pre=T(0, ys, ztop - sh), world=np.eye(4)))

    # flat planks: x = -pitch/2 - k pitch (mirrored about x = 0)
    nf = int(np.clip(round(h / (p["bw"] + p["gap"])), 1, 32))
    pitch = h / nf
    bw = pitch - p["gap"]
    pd = [bevel("all", min(0.3 * bt, 0.2 * bw), lv["pb"])] if lv["pb"] and bt > 3 * f and bw > 6 * f else []
    pd += loopcuts("y", lv["plcut"])
    arr = [{"mode": "linear", "count": nf, "offset": [-round(pitch, 4), 0.0, 0.0]}] if nf > 1 else []
    bp.add(PartSpec("planks", "plank", "stringers", "plank", {"type": "box", "size": [bw, Wd, bt]},
                    attach="stringer_top", details=list(pd), pre=T(-pitch / 2, 0, ztop), arrays=arr,
                    mirror_ops=["x"], world=np.eye(4)))

    # ramps: stringer beams, planks and posts along the slope (left side, mirrored about x = 0)
    if p["ramps"]:
        u = np.array([-np.cos(a), 0.0, -np.sin(a)])
        n = np.array([-np.sin(a), 0.0, np.cos(a)])
        J = np.array([-h, 0.0, ztop])
        Lb = (ztop - sh * np.cos(a)) / np.sin(a)
        p0 = J + np.array([0.0, ys, 0.0]) - 0.5 * sh * n
        pose, _ = aim(p0 - 0.12 * u, p0 + Lb * u)
        bp.add(PartSpec("ramp_stringers", "stringer", "stringers", "wood",
                        {"type": "box", "size": [round(sw - 0.02, 4), sh, round(Lb + 0.12, 4)]}, attach="stringer_end_sunk",
                        details=list(sd[:1]) if sd and sd[0][0] == "bevel" else [], pre=pose,
                        mirror_ops=["x", "y"], world=np.eye(4)))
        nr = max(1, int(round(Lb / (p["bw"] + p["gap"]))))
        nr = min(nr, 32)
        pr = Lb / nr
        bwr = pr - p["gap"]
        pdr = [bevel("all", min(0.3 * bt, 0.2 * bwr), lv["pb"])] if lv["pb"] and bt > 3 * f and bwr > 6 * f else []
        pdr += loopcuts("y", lv["plcut"])
        step = pr * u
        origin = J + 0.5 * step
        arr = [{"mode": "linear", "count": nr, "offset": [round(step[0], 4), 0.0, round(step[2], 4)]}] if nr > 1 else []
        bp.add(PartSpec("ramp_planks", "plank", "ramp_stringers", "plank", {"type": "box", "size": [bwr, Wd, bt]},
                        attach="stringer_top", details=pdr, pre=T(*origin) @ R(0, -np.degrees(a), 0), arrays=arr,
                        mirror_ops=["x"], world=np.eye(4)))
        if p["sills"]:
            sd2 = max(0.3, 3 * f)
            end = p0 + Lb * u
            bp.add(PartSpec("sills", "sill", "ramp_stringers", "wood",
                            {"type": "box", "size": [sd2, Wd + 0.3, round(max(sh * np.cos(a) + 0.04, 0.2), 4)]},
                            attach="ramp_foot", pre=T(end[0] - 0.4 * sd2, 0, 0), mirror_ops=["x"], world=np.eye(4)))

    # trestle legs under the flat part, straight (splay 0) or splayed outwards, with a cross bar
    beta = np.radians(p["splay"])
    nt = int(np.clip(round(h / p["ps"]), 1, 6))
    pstr = (h - 0.3) / (nt - 0.5) if nt > 1 else 0.0
    xk = -h + 0.3
    lw = max(p["lw"], 3 * f)
    ctop = np.array([xk, ys, ztop - 0.5 * sh])
    uleg = np.array([0.0, np.sin(beta), -np.cos(beta)])
    zf = 0.5 * lw * np.sin(beta)
    Ll = (ctop[2] - zf) / np.cos(beta)
    pose, _ = aim(ctop, ctop + Ll * uleg)
    arr = [{"mode": "linear", "count": nt, "offset": [round(pstr, 4), 0.0, 0.0]}] if nt > 1 else []
    ld = [bevel("all", min(0.2 * lw, 0.03), lv["sb"])] if lv["sb"] and lw > 6 * f else []
    bp.add(PartSpec("legs", "leg", "stringers", "wood", {"type": "box", "size": [lw, lw, round(Ll, 4)]},
                    attach="stringer_bottom_sunk", details=ld, pre=pose, arrays=arr, mirror_ops=["x", "y"],
                    world=np.eye(4)))
    zc = zf + 0.38 * (ctop[2] - zf)
    Y = ys + (ctop[2] - zc) * np.tan(beta)
    cb = max(0.08, 2.5 * f)
    pose, _ = aim((xk, -Y, zc), (xk, Y, zc))
    bp.add(PartSpec("crossbars", "crossbar", "legs", "wood",
                    {"type": "box", "size": [cb, cb, round(2 * Y + lw - 0.04, 4)]}, attach="between_legs",
                    pre=pose @ T(0, 0, -0.5 * lw + 0.02), arrays=list(arr), mirror_ops=["x"], world=np.eye(4)))

    # handrails: posts on the plank ends, two rails, caps
    m = max(2, int(round(h / p["pst"] + 0.5)))
    m = min(m, 16)
    pst = h / (m - 0.5)
    pfaces = [-h + k * pitch + 0.5 * p["gap"] for k in range(nf)] + [-h + (k + 1) * pitch - 0.5 * p["gap"] for k in range(nf)]
    for _ in range(12):   # post faces must not share a plane with a plank end (flush rule)
        if not any(abs(-h + j * pst + s * pw / 2 - e) < 0.004 for j in range(m) for s in (-1, 1) for e in pfaces):
            break
        pw += 0.005
    yp = Wd / 2 + pw / 2 - 0.015
    zb = ztop - 0.1
    ph = hz + Hr - zb
    pdet = [bevel("top_ring", min(0.2 * pw, 0.02), 1)] if lv["sb"] and not lv["caps"] and pw > 6 * f else []
    pdet += loopcuts("z", lv["pcut"])
    bp.add(PartSpec("posts", "post", "planks", "post", {"type": "box", "size": [pw, pw, round(ph, 4)]},
                    attach="plank_end_sunk", details=pdet, pre=T(-h, yp, zb),
                    arrays=[{"mode": "linear", "count": m, "offset": [round(pst, 4), 0.0, 0.0]}],
                    mirror_ops=["x", "y"], world=np.eye(4)))
    rt = max(0.05, 2.5 * f)
    rt = min(rt, 0.7 * pw)
    rz = (Hr - 0.1 - rt, 0.45 * Hr)
    bp.add(PartSpec("rails", "rail", "posts", "post", {"type": "box", "size": [round(2 * h + pw - 0.03, 4), rt, rt]},
                    attach="through_posts", details=loopcuts("x", lv["cut"]), pre=T(0, yp, hz + rz[1] - rt / 2),
                    arrays=[{"mode": "linear", "count": 2, "offset": [0.0, 0.0, round(rz[0] - rz[1], 4)]}],
                    mirror_ops=["y"], world=np.eye(4)))
    if lv["caps"] and p["caps_on"]:
        cw = pw + max(0.04, 2 * f)
        ch = max(0.06, 2 * f)
        if lv["caps"] == 1:
            prim = {"type": "box", "size": [cw, cw, ch]}
        else:
            prim = {"type": "cone", "segments": 4, "size": [cw, cw, 2.2 * ch]}
        bp.add(PartSpec("caps", "post_cap", "posts", "accent", prim, attach="post_top", pre=T(-h, yp, hz + Hr),
                        arrays=[{"mode": "linear", "count": m, "offset": [round(pst, 4), 0.0, 0.0]}],
                        mirror_ops=["x", "y"], world=np.eye(4)))

    if p["ramps"]:
        Lrun = float(Lb * np.cos(a))                  # horizontal run of the ramp planks
        hp = (Lrun - 0.15) / max(1, int(round(Lrun / p["pst"])))
        nrp = max(1, int(round(Lrun / p["pst"])))
        tn = np.tan(a)
        zline = lambda x: ztop - (abs(x) - h) * tn   # plank underside line along the ramp
        x1 = -h - hp
        bp.add(PartSpec("ramp_posts", "post", "ramp_planks", "post", {"type": "box", "size": [pw, pw, round(Hr + bt + 0.1, 4)]},
                        attach="plank_end_sunk", pre=T(x1, yp, zline(x1) - 0.1),
                        arrays=[{"mode": "linear", "count": nrp, "offset": [-round(hp, 4), 0.0, -round(hp * tn, 4)]}]
                        if nrp > 1 else [], mirror_ops=["x", "y"], world=np.eye(4)))
        runx = nrp * hp
        xm = -h - runx / 2
        lrail = runx / np.cos(a) + pw
        z_t = (Hr - 0.1 - rt) + bt
        z_m = 0.45 * Hr + bt
        zc0 = zline(xm) + z_m - rt / 2 + 0.0
        bp.add(PartSpec("ramp_rails", "rail", "ramp_posts", "post", {"type": "box", "size": [round(lrail, 4), round(0.8 * rt, 4), rt]},
                        attach="through_posts", details=loopcuts("x", lv["cut"] // 2), pre=T(xm, yp, zc0) @ R(0, -np.degrees(a), 0),
                        arrays=[{"mode": "linear", "count": 2, "offset": [0.0, 0.0, round(z_t - z_m, 4)]}],
                        mirror_ops=["x", "y"], world=np.eye(4)))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    return finish(KIND, BUDGETS, _params, _blueprint, LEVELS, START, rng, budget, preset, cfg)
