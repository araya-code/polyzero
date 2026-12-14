"""rocket (scifi_vehicles): 1-3 stacked stages (cylinders, frustum interstages), a nose cone and a thin antenna,
3-6 wedge fins (radial array, optionally canted = tilted), engine bells (one, or a radial cluster), optional
landing legs (splayed struts, radial array) with pads, porthole windows (linear array), an accent stripe and side
boosters (part-level mirror x). 5-46 m stack, under 50 m with antenna and legs (the Judge's size gate caps the kind's 60 m at 50 m).

Tree: stage_1 -> interstage_1 -> stage_2 -> ... -> nose -> antenna; stage_1 -> fins, bells, stripe,
legs -> pads, booster -> booster_nose; windows on the top stage.

Flush rule: stages, interstages and the nose are stacked (touching discs face opposite ways); fins, bells,
windows, legs and boosters are sunk into the body with their own faces off every body plane; the stripe is wider
than its stage, so its walls are offset, never coplanar.
"""
import numpy as np

from ..grammar import (Blueprint, PartSpec, R, T, apothem, chance, draw, draw_int, feature_floor, fit_budget,
                       jitter_colour, snap)

KIND = "rocket"
FAMILY = "scifi_vehicles"
BUDGETS = ("tiny", "small", "medium")
TAGS = ("array", "tilted", "thin", "axisym", "hierarchy")

BASE = {"body": "#E8E8EC", "accent": "#C0392B", "dark": "#2B2D42", "glass": "#5DADE2", "metal": "#8A8F98",
        "gold": "#F2C14E"}

LEVELS = [
    {"seg": 8, "cuts": 0, "bell_seg": 6, "win_seg": 6, "recess": False, "nose_cuts": 0, "win_inset": False},
    {"seg": 8, "cuts": 1, "bell_seg": 8, "win_seg": 8, "recess": True, "nose_cuts": 0, "win_inset": False},
    {"seg": 12, "cuts": 1, "bell_seg": 8, "win_seg": 8, "recess": True, "nose_cuts": 1, "win_inset": True},
    {"seg": 12, "cuts": 3, "bell_seg": 10, "win_seg": 10, "recess": True, "nose_cuts": 1, "win_inset": True},
    {"seg": 16, "cuts": 3, "bell_seg": 12, "win_seg": 12, "recess": True, "nose_cuts": 2, "win_inset": True},
    {"seg": 16, "cuts": 6, "bell_seg": 12, "win_seg": 12, "recess": True, "nose_cuts": 3, "win_inset": True},
    {"seg": 16, "cuts": 10, "bell_seg": 16, "win_seg": 16, "recess": True, "nose_cuts": 4, "win_inset": True},
    {"seg": 16, "cuts": 15, "bell_seg": 16, "win_seg": 16, "recess": True, "nose_cuts": 5, "win_inset": True},
    {"seg": 16, "cuts": 22, "bell_seg": 16, "win_seg": 16, "recess": True, "nose_cuts": 6, "win_inset": True},
    {"seg": 16, "cuts": 30, "bell_seg": 16, "win_seg": 16, "recess": True, "nose_cuts": 8, "win_inset": True},
]
START = {"tiny": 1, "small": 4, "medium": 6}
MAX_STAGES = {"tiny": 2, "small": 2, "medium": 3}


def _params(rng, budget, preset):
    p = {}
    p["H"] = snap(draw(rng, preset, 20.0, 5.0, 46.0))  # + antenna and legs stays under the 50 m size gate
    p["ratio"] = draw(rng, preset, 0.1, 0.07, 0.16)                 # body diameter / height
    p["stages"] = draw_int(rng, preset, 2, 2 if budget == "medium" else 1, MAX_STAGES[budget])
    p["narrow"] = draw(rng, preset, 0.75, 0.6, 0.9)                 # upper stage diameter / lower
    p["nose"] = draw(rng, preset, 1.6, 1.0, 2.6)                    # nose length / its diameter
    p["fins"] = 4 if preset == "plain" else int(rng.choice([3, 4, 6]))
    p["fin_span"] = draw(rng, preset, 0.55, 0.35, 0.8)              # x D
    p["fin_chord"] = draw(rng, preset, 0.18, 0.12, 0.25)            # x stage_1 length
    p["cant"] = 0.0
    if preset == "hard" or (preset == "varied" and chance(rng, 0.5)):
        p["cant"] = float(rng.choice([-1, 1])) * snap(float(rng.uniform(12.0, 20.0)), 0.5)
    p["cluster"] = budget != "tiny" and preset != "plain" and (budget == "medium" or chance(rng, 0.5))
    p["cluster_n"] = int(rng.choice([3, 4]))
    p["legs"] = budget != "tiny" and (preset == "hard" or (preset == "varied" and chance(rng, 0.4)))
    p["splay"] = snap(float(rng.uniform(15.0, 35.0)), 0.5)
    p["boosters"] = budget != "tiny" and preset != "plain" and chance(rng, 0.35)
    if p["boosters"]:
        p["fins"], p["legs"] = 4, False        # fins at 45 degrees clear the boosters at 0 / 180
    p["windows"] = draw_int(rng, preset, 2, 1, 3)
    p["stripes"] = preset != "plain" and (budget == "medium" or chance(rng, 0.6))
    p["antenna"] = preset != "varied" or chance(rng, 0.7)
    colours = {k: jitter_colour(rng, v, 0.0 if preset == "plain" else 0.12) for k, v in BASE.items()}
    if preset != "plain" and chance(rng, 0.3):
        colours["body"], colours["metal"] = colours["metal"], colours["body"]
    p["colours"] = colours
    return p


def _seg(pref, fins, boosters):
    """Stage segments: fin roots sit on flat faces (face centres every 360/n degrees from -90)."""
    if boosters:            # fins at 45 degrees, boosters at 0 / 180
        ok = (8, 16)
    elif fins == 4:
        ok = (8, 12, 16)
    else:                   # 3 or 6 fins
        ok = (12,)
    return min(ok, key=lambda n: (abs(n - pref), n))


def _cuts(m):
    return [("loopcut", {"axis": "z", "position": round((j + 1) / (m + 1), 4)}) for j in range(m)]


def _blueprint(p, budget, lv):
    H, D = p["H"], p["ratio"] * p["H"]
    diag = float(np.linalg.norm([D * 2.5, D * 2.5, H]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])
    n = _seg(lv["seg"], p["fins"], p["boosters"])
    k = p["stages"]

    # the stack (bells hang below stage_1 at z < 0; the ground snap lifts the model)
    diams = [snap(D * p["narrow"] ** i, 0.005) for i in range(k)]
    nose_h = snap(p["nose"] * diams[-1], 0.01)
    inter_h = snap(0.25 * D, 0.01)
    body_h = H - nose_h - (k - 1) * inter_h - 0.12 * H
    shares = np.array([1.0, 0.6, 0.4][:k])
    lengths = [snap(v, 0.01) for v in body_h * shares / shares.sum()]

    z = 0.0
    parent = None
    bases = []
    for i in range(k):
        name = f"stage_{i + 1}"
        m = lv["cuts"] if i == 0 or budget == "medium" else lv["cuts"] // (i + 1)
        bases.append(z)
        bp.add(PartSpec(name, "hull", parent, "body" if i % 2 == 0 else "metal",
                        {"type": "cyl", "segments": n, "size": [diams[i], diams[i], lengths[i]]},
                        attach="ground" if parent is None else "stack_on_top", details=_cuts(m), world=T(0, 0, z)))
        parent = name
        z += lengths[i]
        if i < k - 1:
            iname = f"interstage_{i + 1}"
            bp.add(PartSpec(iname, "hull", parent, "dark",
                            {"type": "cyl", "segments": n, "size": [diams[i], diams[i], inter_h]},
                            attach="stack_on_top",
                            details=[("taper", {"axis": "z", "factor": round(diams[i + 1] / diams[i], 4)})],
                            world=T(0, 0, z)))
            parent = iname
            z += inter_h
    top = f"stage_{k}"
    bp.add(PartSpec("nose", "nose_cone", parent, "accent",
                    {"type": "cone", "segments": n, "size": [diams[-1], diams[-1], nose_h]},
                    attach="stack_on_top", details=_cuts(lv["nose_cuts"]), world=T(0, 0, z)))
    z_tip = z + nose_h
    if p["antenna"]:
        da = snap(max(0.009 * H, 2.2 * f), 0.002)
        la = snap(0.05 * H, 0.01)
        bp.add(PartSpec("antenna", "antenna", "nose", "metal", {"type": "cyl", "segments": 6, "size": [da, da, la]},
                        attach="sunk_in_tip", world=T(0, 0, z_tip - 0.2 * la)))

    # fins: wedges, root edge sunk into a flat face of stage_1, optionally canted about the radial axis (tilted)
    d1, l1 = diams[0], lengths[0]
    ap = apothem(d1 / 2, n)
    span = snap(p["fin_span"] * d1, 0.005)
    chord = snap(p["fin_chord"] * l1, 0.01)
    side = d1 * np.sin(np.pi / n)                        # flat face width
    cant = p["cant"]
    if cant:  # the canted root swings sideways by chord * sin(cant): keep it within the flat face
        chord = min(chord, snap(0.9 * side / np.sin(np.radians(abs(cant))), 0.01))
    t_fin = snap(max(0.035 * d1, 2.5 * f), 0.002)
    e = max(0.08 * span, 2 * f)
    zf = 0.05 * l1
    fin_pre = T(ap - e, 0, zf + chord / 2) @ R(cant, 0, 0) @ T((span + e) / 2, 0, -chord / 2) @ R(0, 0, 90)
    offset = 45.0 if p["boosters"] else 0.0
    bp.add(PartSpec("fins", "fin", "stage_1", "accent", {"type": "wedge", "size": [t_fin, span + e, chord]},
                    attach="flat_face_sunk", pre=fin_pre,
                    arrays=[{"mode": "radial", "count": p["fins"], "axis": "z", "angle": 360}],
                    world=R(0, 0, offset)))

    # engine bells under stage_1: throat sunk into the hull, open end recessed
    hb = snap(0.08 * H, 0.01)
    sink = 0.15 * hb
    bell_d = [("taper", {"axis": "z", "factor": 0.6})]
    if lv["recess"]:
        bell_d.append(("extrude", {"faces": "bottom", "distance": -round(0.45 * hb, 4),
                                   "inset": round(max(1.5 * f, 0.06 * d1), 4)}))
    if p["cluster"]:
        c = p["cluster_n"]
        db = snap(0.85 * 0.5 * d1 / (0.55 / np.sin(np.pi / c) + 0.5), 0.005)
        rb = 0.55 * db / np.sin(np.pi / c)
        bp.add(PartSpec("bells", "engine", "stage_1", "dark",
                        {"type": "cyl", "segments": lv["bell_seg"], "size": [db, db, hb]},
                        attach="sunk_under", pre=T(rb, 0, -hb + sink), details=bell_d,
                        arrays=[{"mode": "radial", "count": c, "axis": "z", "angle": 360}],
                        world=R(0, 0, offset + 180.0 / c)))
    else:
        db = snap(0.6 * d1, 0.005)
        bp.add(PartSpec("bells", "engine", "stage_1", "dark",
                        {"type": "cyl", "segments": lv["bell_seg"], "size": [db, db, hb]},
                        attach="sunk_under", details=bell_d, world=T(0, 0, -hb + sink)))

    # landing legs: splayed struts (tilted) between the fins; pads at the feet, below the bells
    if p["legs"]:
        c = p["fins"]
        wl = snap(max(0.05 * d1, 3 * f), 0.005)
        z_att = 0.22 * l1
        z_foot = -hb - 0.04 * H
        L = snap((z_att - z_foot) / np.cos(np.radians(p["splay"])), 0.01)
        leg_pre = T(ap - 1.6 * wl, 0, z_att) @ R(0, -p["splay"], 0) @ T(0, 0, -L)
        foot = leg_pre @ np.array([0.0, 0.0, 0.0, 1.0])
        rot = R(0, 0, offset + 180.0 / c)
        bp.add(PartSpec("legs", "landing_leg", "stage_1", "metal", {"type": "box", "size": [wl, wl, L]},
                        attach="sunk_strut", pre=leg_pre,
                        arrays=[{"mode": "radial", "count": c, "axis": "z", "angle": 360}], world=rot))
        pw = snap(3.2 * wl, 0.005)
        ph = snap(max(0.8 * wl, 2 * f), 0.005)
        bp.add(PartSpec("pads", "landing_pad", "legs", "dark", {"type": "box", "size": [pw, pw, ph]},
                        attach="foot", pre=T(foot[0], 0, foot[2] - ph / 2),
                        arrays=[{"mode": "radial", "count": c, "axis": "z", "angle": 360}], world=rot))

    # windows: short cylinders lying on the -y flat face of the top stage, outer disc proud of it
    wt = k - 1
    dw = diams[wt]
    apw = apothem(dw / 2, n)
    dwin = snap(min(0.3 * dw, 1.6 * dw * np.sin(np.pi / n)), 0.005)
    proud = max(0.02 * dw, 2 * f)
    tw = snap(0.06 * dw + proud, 0.005)
    zw = bases[wt] + 0.6 * lengths[wt]
    pitch = 1.6 * dwin
    nwin = max(1, min(p["windows"], int((0.32 * lengths[wt] - dwin) // pitch) + 1))
    win_frame = T(0, -(apw + proud - tw), zw)
    inset = round(0.2 * dwin, 4)
    r_in = dwin / 2 - inset   # the frame ring and the glass both keep edges well above the sliver size
    framed = lv["win_inset"] and inset >= 0.6 * f and 2 * r_in * np.sin(np.pi / lv["win_seg"]) >= 0.6 * f
    if nwin > 1:
        wdet = [("inset", {"faces": "side_-y", "width": inset})] if framed else []
        bp.add(PartSpec("windows", "window", top, "glass",
                        {"type": "cyl", "segments": lv["win_seg"], "size": [dwin, dwin, tw]},
                        attach="flat_face_sunk", pre=win_frame @ R(90, 0, 0), details=wdet,
                        arrays=[{"mode": "linear", "count": nwin, "offset": [0.0, 0.0, round(pitch, 4)]}],
                        world=np.eye(4)))
    else:
        wdet = [("inset", {"faces": "top", "width": inset})] if framed else []
        bp.add(PartSpec("windows", "window", top, "glass",
                        {"type": "cyl", "segments": lv["win_seg"], "size": [dwin, dwin, tw]},
                        attach="flat_face_sunk", details=wdet, world=win_frame @ R(90, 0, 0)))

    if p["stripes"]:
        s_w = max(0.015 * d1, 2 * f)
        hs = snap(0.05 * l1, 0.01)
        ds = snap(d1 + 2 * s_w, 0.005)
        bp.add(PartSpec("stripe", "trim", "stage_1", "gold",
                        {"type": "cyl", "segments": n, "size": [ds, ds, hs]},
                        attach="wrap_stage", world=T(0, 0, 0.6 * l1)))

    if p["boosters"]:
        bd = snap(0.4 * d1, 0.005)
        bl = snap(0.55 * l1, 0.01)
        nb = 8 if n == 8 else 12
        xb = ap + apothem(bd / 2, nb) - 0.15 * bd
        zb = 0.08 * l1
        bp.add(PartSpec("booster", "booster", "stage_1", "body",
                        {"type": "cyl", "segments": nb, "size": [bd, bd, bl]},
                        attach="strap_on", world=T(xb, 0, zb), part_mirror="x"))
        bp.add(PartSpec("booster_nose", "nose_cone", "booster", "accent",
                        {"type": "cone", "segments": nb, "size": [bd, bd, snap(1.2 * bd, 0.01)]},
                        attach="stack_on_top", world=T(xb, 0, zb + bl)))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
