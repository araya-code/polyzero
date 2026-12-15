"""throne (medieval_fantasy): a seat block with a cushion, raised on a 0-3 step platform, a tall back (straight or
reclined 12-20 deg), armrests with caps (and optional knobs) and a row of finials (balls or spikes) along the back
top; optional canopy (four posts on the top step, a roof slab, a pyramid peak). 1.2-3 m tall to the back top.

Tree: step_0 -> step_1 -> ... -> base (seat block) -> {cushion, back -> finials, arms -> arm_caps -> knobs};
top step -> posts -> roof -> peak. With 0 steps the base is the root (and there is no canopy).
Contact: steps, base, cushion, caps, posts, roof and peak are stacked (opposite-facing touching faces); the back is
sunk 10 mm (plus its recline drop) into the base top, the arms 20 mm into the base top with their rear ends half the
back's thickness inside the back; finials and knobs sink into their parent's top face.
Flush rule: every stacked box is inset 3+ cm (steps grow 12 cm at the sides, 25 cm at the front, 8 cm at the back),
the arms stand 15 mm inside the base sides and the back is 4 cm narrower than the base.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, fit_budget, snap
from ..parts_medieval_a import ball_res, cuts, distinct, fit, palette

KIND = "throne"
FAMILY = "medieval_fantasy"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "hierarchy")

BASE = {"frame": "#6E4A2F", "back": "#6E4A2F", "stone": "#8A8F98", "cushion": "#B23A3A", "gold": "#D9A93B",
        "cloth": "#5B3A8C"}
FRAMES = ("#6E4A2F", "#8B5E3C", "#4A2E1F", "#5C626E", "#A7ADB5")
STONES = ("#8A8F98", "#B8B2A6", "#6B6F78")
CUSHIONS = ("#B23A3A", "#2F5D9B", "#2E6B3A", "#5B3A8C")

# bevel: box bevel segments (0 = none); cuts: back/post loopcuts; scuts: step/base loopcuts; ball: (seg, rings);
# cush: cushion bevel segments
LEVELS = [
    {"bevel": 1, "cuts": 0, "scuts": 0, "ball": (8, 4), "cush": 1},
    {"bevel": 1, "cuts": 2, "scuts": 1, "ball": (8, 6), "cush": 2},
    {"bevel": 2, "cuts": 2, "scuts": 2, "ball": (12, 6), "cush": 2},
    {"bevel": 2, "cuts": 4, "scuts": 3, "ball": (12, 8), "cush": 2},
    {"bevel": 2, "cuts": 6, "scuts": 4, "ball": (16, 8), "cush": 2},
    {"bevel": 2, "cuts": 9, "scuts": 6, "ball": (16, 10), "cush": 2},
    {"bevel": 2, "cuts": 12, "scuts": 8, "ball": (16, 12), "cush": 2},
    {"bevel": 2, "cuts": 16, "scuts": 12, "ball": (16, 16), "cush": 2},
    {"bevel": 2, "cuts": 20, "scuts": 16, "ball": (16, 16), "cush": 2},
    {"bevel": 2, "cuts": 24, "scuts": 20, "ball": (16, 16), "cush": 2},
]
SPIKE = (4, 4, 4, 6, 8, 8, 12, 16, 16, 16, 16)     # spike finial segments per level
START = {"small": 0, "medium": 4}
LEVELS = [dict(lv, i=i + 1) for i, lv in enumerate(LEVELS)]


def _params(rng, budget, preset):
    p = {}
    p["n_steps"] = 1 if preset == "plain" else draw_int(rng, preset, 1, 0, 3)
    p["hs"] = snap(draw(rng, preset, 0.15, 0.12, 0.2), 0.005)
    p["W"] = snap(draw(rng, preset, 0.9, 0.7, 1.2), 0.01)
    p["D"] = snap(draw(rng, preset, 0.75, 0.6, 0.95), 0.01)
    p["seat_h"] = draw(rng, preset, 0.45, 0.38, 0.52)
    p["hc"] = snap(draw(rng, preset, 0.08, 0.06, 0.1), 0.005)
    p["tb"] = snap(draw(rng, preset, 0.1, 0.07, 0.15), 0.005)
    rec = {"plain": 0.0, "varied": 0.4, "hard": 0.75}[preset]
    p["beta"] = draw(rng, preset, 15.0, 12.0, 20.0) if chance(rng, rec) else 0.0
    p["canopy"] = p["n_steps"] >= 1 and preset != "plain" and chance(rng, 0.3 if preset == "varied" else 0.4)
    p["H"] = draw(rng, preset, 1.8, 1.2, 2.4 if p["canopy"] else 3.0)
    p["ha"] = draw(rng, preset, 0.25, 0.2, 0.32)
    p["n_fin"] = draw_int(rng, preset, 5, 3, 9)
    p["fin_style"] = "ball" if preset == "plain" else str(rng.choice(["ball", "spike"]))
    p["fin_scale"] = draw(rng, preset, 0.55, 0.45, 0.6)
    p["knobs"] = True if preset == "plain" else chance(rng, 0.5 if preset == "varied" else 0.7)
    p["peak"] = p["canopy"] and chance(rng, 0.6)
    c = palette(rng, BASE, preset, 0.1)
    if preset != "plain":
        c["frame"] = palette(rng, {"f": str(rng.choice(FRAMES))}, preset, 0.06)["f"]
        c["back"] = c["frame"] if chance(rng, 0.6) else palette(rng, {"b": str(rng.choice(FRAMES))}, preset, 0.06)["b"]
        c["stone"] = palette(rng, {"s": str(rng.choice(STONES))}, preset, 0.06)["s"]
        c["cushion"] = palette(rng, {"c": str(rng.choice(CUSHIONS))}, preset, 0.06)["c"]
    else:
        c["back"] = c["frame"]
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    n, hs, W, D, b = p["n_steps"], p["hs"], p["W"], p["D"], p["beta"]
    tb, hc = p["tb"], p["hc"]
    canopy = p["canopy"]
    f = feature_floor(float(np.linalg.norm([W + 1.0, D + 1.2, p["H"] + 0.4])))
    bp = Blueprint(KIND, budget, p["colours"])
    sb, cb = float(np.sin(np.radians(b))), float(np.cos(np.radians(b)))

    # steps ---------------------------------------------------------------------------------------------------------
    pw = snap(max(0.06, 0.06 * W), 0.005)
    mx = 0.08 + (pw + 0.1 if canopy else 0.0)
    my_b = 0.06 + (pw + 0.06 if canopy else 0.0)
    my_f = 0.18 + (pw + 0.06 if canopy else 0.0)
    top_lo, top_hi = -D / 2 - my_f, D / 2 + my_b
    Xt = W + 2 * mx
    parent = None
    for k in range(n):
        g = n - 1 - k
        X = round(Xt + 2 * 0.12 * g, 4)
        lo, hi = top_lo - 0.25 * g, top_hi + 0.08 * g
        sdet = []
        w = fit(max(f, 0.12 * hs), hs, f)
        if lv["bevel"] and w:
            sdet.append(("bevel", {"edges": "top_ring", "width": w, "segments": lv["bevel"]}))
        sdet += cuts("x", lv["scuts"], 0.05, 0.95)
        bp.add(PartSpec(f"step_{k}", "step", parent, "stone", {"type": "box", "size": [X, round(hi - lo, 4), hs]},
                        attach="ground" if parent is None else "stacked_on_step", details=sdet,
                        world=T(0, round((lo + hi) / 2, 4), k * hs)))
        parent = f"step_{k}"
    top_step = parent
    zs = n * hs

    # seat ----------------------------------------------------------------------------------------------------------
    hb = snap(p["seat_h"] - hc, 0.005)
    zt = zs + hb
    bdet = []
    w = fit(max(f, 0.06 * hb), hb, f)
    if lv["bevel"] and w:
        bdet.append(("bevel", {"edges": "top_ring", "width": w, "segments": lv["bevel"]}))
    bdet += cuts("z", lv["scuts"], 0.1, 0.9)
    bp.add(PartSpec("base", "seat_base", parent, "frame", {"type": "box", "size": [W, D, hb]},
                    attach="ground" if parent is None else "stacked_on_step", details=bdet, world=T(0, 0, zs)))

    # back ----------------------------------------------------------------------------------------------------------
    yc = D / 2 - tb / 2 - 0.03
    z0 = zt - 0.01 - (tb / 2) * sb
    Hk = snap(max(p["H"] - z0, p["seat_h"] + 0.6) / cb, 0.005)
    Wk = round(W - 0.04, 4)
    pose_back = T(0, yc, z0) @ R(-b, 0, 0)
    kdet = []
    w = fit(max(f, 0.1 * tb), tb, f)
    if lv["bevel"] and w:
        kdet.append(("bevel", {"edges": "all", "width": w, "segments": 1}))
    kdet += cuts("z", lv["cuts"], 0.08, 0.95)
    bp.add(PartSpec("back", "back", "base", "back", {"type": "box", "size": [Wk, tb, Hk]}, attach="sunk_in_seat",
                    details=kdet, world=pose_back))
    y_ff = yc - (tb / 2) * cb + (0.01 / cb) * sb       # back front face at the base top

    # finials along the back top -------------------------------------------------------------------------------------
    nf = p["n_fin"]
    s, r = lv["ball"]
    if p["fin_style"] == "ball":
        d = snap(max(p["fin_scale"] * tb, 3 * f), 0.002)
        fs, fr = ball_res(d, s, r, f)
        fprim = {"type": "uvsphere", "segments": fs, "rings": fr, "size": [d, d, d]}
        sink = 0.25 * d
        ftop = 0.75 * d
    else:
        d = snap(max(0.5 * tb, 3 * f), 0.002)
        fprim = {"type": "cone", "segments": SPIKE[lv["i"]], "size": [d, d, snap(2.6 * d, 0.005)]}
        sink = 0.01
        ftop = 2.6 * d - 0.01
    span = Wk - 0.1 - d
    while nf > 2 and span / (nf - 1) < 1.5 * d:
        nf -= 1
    pitch = span / (nf - 1)
    bp.add(PartSpec("finials", "finial", "back", "gold", fprim, attach="sunk_on_top",
                    pre=T(-span / 2, 0, Hk - sink),
                    arrays=[{"mode": "linear", "count": nf, "offset": [round(pitch, 4), 0.0, 0.0]}], world=pose_back))

    # arms ------------------------------------------------------------------------------------------------------------
    wa = snap(max(0.07, 0.09 * W), 0.005)
    ha = snap(p["ha"], 0.005)
    xa = W / 2 - 0.015 - wa / 2
    y_r = y_ff + 0.5 * tb
    y_f = -D / 2 - 0.03
    La = y_r - y_f
    adet = []
    w = fit(max(f, 0.1 * wa), wa, f)
    if lv["bevel"] and w:
        adet.append(("bevel", {"edges": "top_ring", "width": w, "segments": 1}))
    adet += cuts("y", min(lv["cuts"], 12), 0.1, 0.9)
    bp.add(PartSpec("arms", "arm", "base", "frame", {"type": "box", "size": [wa, round(La, 4), round(ha + 0.02, 4)]},
                    attach="sunk_in_seat_and_back", pre=T(xa, (y_r + y_f) / 2, zt - 0.02), details=adet,
                    mirror_ops=["x"], world=np.eye(4)))
    tc = snap(max(0.03, 3 * f), 0.005)
    wc = snap(wa + 0.03, 0.005)
    yc_r = y_ff + (ha + 0.01) * sb / cb + 0.25 * tb
    yc_f = y_f - 0.03
    cdet = []
    w = fit(max(f, 0.2 * tc), tc, f)
    if lv["bevel"] and w:
        cdet.append(("bevel", {"edges": "top_ring", "width": w, "segments": lv["bevel"]}))
    bp.add(PartSpec("arm_caps", "arm_cap", "arms", "frame", {"type": "box", "size": [wc, round(yc_r - yc_f, 4), tc]},
                    attach="stacked_on_arm", pre=T(xa, (yc_r + yc_f) / 2, zt + ha), details=cdet,
                    mirror_ops=["x"], world=np.eye(4)))
    if p["knobs"]:
        dk = snap(min(wc - 0.01, 0.09), 0.005)
        ks, kr = ball_res(dk, s, r, f)
        bp.add(PartSpec("knobs", "knob", "arm_caps", "gold",
                        {"type": "uvsphere", "segments": ks, "rings": kr, "size": [dk, dk, dk]}, attach="sunk_on_top",
                        pre=T(xa, yc_f + 0.01 + dk / 2, zt + ha + tc - 0.25 * dk), mirror_ops=["x"], world=np.eye(4)))

    # cushion -------------------------------------------------------------------------------------------------------
    wcu = round(2 * (xa - wa / 2) - 0.02, 4)
    cy_f, cy_r = -D / 2 + 0.03, y_ff - 0.01
    w = fit(max(f, 0.25 * hc), hc, f)
    cudet = [("bevel", {"edges": "all", "width": w, "segments": lv["cush"]})] if w else []
    bp.add(PartSpec("cushion", "cushion", "base", "cushion", {"type": "box", "size": [wcu, round(cy_r - cy_f, 4), hc]},
                    attach="stacked_on_seat", details=cudet, world=T(0, (cy_f + cy_r) / 2, zt)))

    # canopy ----------------------------------------------------------------------------------------------------------
    if canopy:
        xp = Xt / 2 - 0.03 - pw / 2
        ycp = (top_lo + top_hi) / 2
        yp = (top_hi - top_lo) / 2 - 0.03 - pw / 2
        back_top = z0 + Hk * cb + (tb / 2) * sb + ftop
        hr = snap(max(0.08, 0.06 * W), 0.005)
        z_r = snap(back_top + 0.15, 0.005)
        Hp = round(z_r - zs, 4)
        pdet = cuts("z", lv["cuts"], 0.08, 0.92)
        bp.add(PartSpec("posts", "canopy_post", top_step, "frame", {"type": "box", "size": [pw, pw, Hp]},
                        attach="stacked_on_step", pre=T(xp, yp, 0), details=pdet, mirror_ops=["x", "y"],
                        world=T(0, ycp, zs)))
        RX, RY = round(2 * xp + pw + 0.12, 4), round(2 * yp + pw + 0.12, 4)
        rdet = []
        w = fit(max(f, 0.15 * hr), hr, f)
        if lv["bevel"] and w:
            rdet.append(("bevel", {"edges": "all", "width": w, "segments": 1}))
        bp.add(PartSpec("roof", "canopy_roof", "posts", "cloth", {"type": "box", "size": [RX, RY, hr]},
                        attach="stacked_on_posts", details=rdet, world=T(0, ycp, z_r)))
        if p["peak"]:
            bp.add(PartSpec("peak", "canopy_peak", "roof", "cloth",
                            {"type": "cone", "segments": 4, "size": [round(0.9 * RX, 4), round(0.9 * RY, 4),
                                                                      snap(0.18 * RX, 0.01)]},
                            attach="stacked_on_roof", world=T(0, ycp, z_r + hr)))
    return bp


def _fix_colours(p):
    c = p["colours"]
    used = ["frame", "back", "cushion", "gold"] + (["stone"] if p["n_steps"] else []) + (["cloth"] if p["canopy"] else [])
    if distinct(c, used) < 3:
        c["cushion"] = BASE["cushion"] if c["frame"] != BASE["cushion"] else CUSHIONS[1]
    return p


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _fix_colours(_params(rng, budget, preset))
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
