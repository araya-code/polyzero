"""hover_car (scifi_vehicles): a sleek low-slung sci-fi vehicle with a bevelled tapered wedge body, side intake
sponsons, glass canopy (elongated bubble, wedge or armoured cabin), 2-4 low-profile hover pads with glow discs
under the corners, canted and swept tail fins (tilted), rear thruster nozzles with glow cores, rear-deck & flank
vent rows, a front chin splitter and head / tail light bars. 3-6 m long.

Tree: body -> canopy, fins (mirror pair), sponsons (mirror pair), vents, side_vents (mirror pair), splitter,
headlight, taillight, thrusters (part-level mirror x) -> thruster_glow, pad_* (part-level mirror x) -> pad_*_glow.

The body is a box tapered along its length (small end at the nose); every surface attachment follows the tapered
top / flank. Flush rule: canopy, sponsons, vents, fins, thrusters and lights are sunk with their own planes off
every body plane; pads hang low from the underside with tops buried; glow discs are smaller than their hosts.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, snap
from ..parts_scifi_a import bevel, cuts, decorrelate, jitter_all, run_sampler

KIND = "hover_car"
FAMILY = "scifi_vehicles"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "hierarchy")

BASE = {"hull": "#C9CED6", "trim": "#2B2D42", "glass": "#4FB3E8", "glow": "#FFB347", "accent": "#C0392B",
        "dark": "#4A4E5A"}

# Level of detail: body bevel segments / loopcuts, pad / canopy / thruster segments, deck & side vents, flags
LEVELS = [
    {"bev": b, "cuts": c, "pad_seg": ps, "glass_seg": gs, "vents": v, "svents": sv,
     "fin_bev": fb, "pad_bev": pb, "rings": r, "sponson_bev": sb, "recess": rc}
    for b, c, ps, gs, v, sv, fb, pb, r, sb, rc in [
        (0, 0, 8, 6, 2, 2, False, False, 3, False, False),
        (1, 0, 8, 8, 3, 2, False, False, 3, False, False),
        (1, 1, 10, 8, 4, 3, False, False, 4, True, False),
        (1, 2, 12, 10, 5, 3, True, False, 4, True, True),
        (1, 3, 12, 10, 6, 4, True, True, 5, True, True),
        (2, 3, 12, 12, 8, 4, True, True, 5, True, True),
        (2, 5, 14, 12, 10, 5, True, True, 6, True, True),
        (2, 8, 16, 14, 12, 6, True, True, 7, True, True),
        (2, 12, 16, 16, 16, 6, True, True, 8, True, True),
        (2, 16, 16, 16, 20, 8, True, True, 10, True, True),
        (2, 22, 16, 16, 24, 10, True, True, 12, True, True),
        (2, 28, 16, 16, 28, 12, True, True, 14, True, True),
        (2, 30, 16, 16, 32, 14, True, True, 16, True, True),
        (2, 30, 16, 16, 32, 18, True, True, 16, True, True),
    ]]
START = {"small": 3, "medium": 9}


def _params(rng, budget, preset):
    decorrelate(rng, preset)
    p = {}
    p["L"] = snap(draw(rng, preset, 4.6, 3.2, 6.0))
    p["W"] = snap(p["L"] * draw(rng, preset, 0.42, 0.34, 0.50))
    p["Hb"] = snap(p["L"] * draw(rng, preset, 0.16, 0.12, 0.21))
    p["taper"] = draw(rng, preset, 0.68, 0.55, 0.84)                # nose size / tail size
    p["hover_h"] = snap(p["Hb"] * draw(rng, preset, 0.26, 0.18, 0.38), 0.005, low=0.06)
    p["pads"] = draw_int(rng, preset, 4, 2, 4)
    p["pad_d"] = snap(p["W"] * draw(rng, preset, 0.34, 0.26, 0.44), 0.005)
    p["pad_x"] = draw(rng, preset, 0.72, 0.60, 0.84)                # corner-mounted repulsor pods
    p["canopy"] = "bubble" if preset == "plain" else str(rng.choice(["bubble", "wedge", "cabin"]))
    p["canopy_y"] = draw(rng, preset, -0.02, -0.10, 0.06)           # forward-biased for a rear engine deck
    p["canopy_l"] = draw(rng, preset, 0.40, 0.32, 0.48)             # elongated sleek canopy
    p["canopy_w"] = draw(rng, preset, 0.60, 0.50, 0.72)             # x W
    p["canopy_h"] = draw(rng, preset, 0.72, 0.55, 0.95)             # x Hb (low sporty roofline)
    p["splitter"] = preset == "plain" or chance(rng, 0.7)
    p["sponsons"] = preset == "plain" or chance(rng, 0.75)
    p["fin_cant"] = snap(float(rng.uniform(18.0, 45.0)) if preset != "plain" else 30.0, 0.5)
    p["fin_sweep"] = 12.0 if preset == "plain" else float(rng.choice([8.0, 12.0, 16.0, 20.0, -8.0]))
    p["fin_h"] = draw(rng, preset, 0.95, 0.65, 1.35)                # x Hb
    p["fin_c"] = draw(rng, preset, 0.22, 0.16, 0.28)                # x L, chord
    p["fin_t"] = snap(p["Hb"] * draw(rng, preset, 0.10, 0.07, 0.14), 0.005, low=0.04)
    p["fin_x"] = draw(rng, preset, 0.36, 0.28, 0.42)                # x W
    p["side_vents"] = preset == "plain" or chance(rng, 0.75)
    p["lights"] = preset == "plain" or chance(rng, 0.9)
    p["thrusters"] = preset == "plain" or chance(rng, 0.85)
    p["glow_size"] = draw(rng, preset, 0.78, 0.65, 0.88)
    colours = jitter_all(rng, preset, BASE, 0.1)
    if preset != "plain" and chance(rng, 0.35):
        colours["hull"], colours["accent"] = colours["accent"], colours["hull"]
    if preset == "hard" or (preset == "varied" and chance(rng, 0.5)):
        colours["trim"] = colours["dark"]
    p["colours"] = colours
    return p


def _blueprint(p, budget, lv):
    L, W, Hb, hh, ft = p["L"], p["W"], p["Hb"], p["hover_h"], p["taper"]
    diag = float(np.linalg.norm([W * 1.2, L, Hb * 2.5]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])
    zb = snap(hh, 0.005)                            # low sleek hover clearance (ground snap lifts lowest pad)

    def s(y):                                       # size factor along body: ft at nose (y=-L/2), 1 at tail (y=L/2)
        return ft + (1.0 - ft) * (y + L / 2) / L

    def top(y):
        return zb + Hb / 2 * (1.0 + s(y))

    def bot(y):
        return zb + Hb / 2 * (1.0 - s(y))

    def half(y):
        return W * s(y) / 2

    # body: box tapered toward the nose (small end at +y, turned 180 deg about z)
    det = [("taper", {"axis": "y", "factor": round(ft, 4)})]
    bw = max(f, snap(0.11 * Hb * ft, 0.005))
    if lv["bev"]:
        det.append(bevel(bw, lv["bev"]))
    det += cuts(lv["cuts"], "y", 0.18, 0.82)
    bp.add(PartSpec("body", "body", None, "hull", {"type": "box", "size": [W, L, Hb]}, attach="ground",
                    details=det, world=T(0, 0, zb) @ R(0, 0, 180)))
    slope = Hb / 2 * (1.0 - ft) / L                 # dz/dy of top face
    flank = W * (1.0 - ft) / (2 * L)                # dx/dy of flank
    alpha = float(np.degrees(np.arctan(flank)))

    # canopy: sleek elongated bubble, wedge windshield or bevelled cabin
    cw, cl, ch = snap(p["canopy_w"] * W, 0.01), snap(p["canopy_l"] * L, 0.01), snap(p["canopy_h"] * Hb, 0.01)
    cy = snap(p["canopy_y"] * L, 0.01)
    zc = top(cy)
    if p["canopy"] == "bubble":
        bp.add(PartSpec("canopy", "canopy", "body", "glass",
                        {"type": "uvsphere", "segments": lv["glass_seg"], "rings": max(3, lv["rings"] // 2 + 2),
                         "size": [cw, cl, ch * 1.45]},
                        attach="top_face_sunk", world=T(0, cy, zc - 0.45 * ch)))
    elif p["canopy"] == "wedge":
        bp.add(PartSpec("canopy", "canopy", "body", "glass", {"type": "wedge", "size": [cw, cl, ch]},
                        attach="top_face_sunk", details=[bevel(max(f, 0.08 * ch), 1)] if lv["bev"] else [],
                        world=T(0, cy, zc - 0.18 * ch)))
    else:
        cd = [("taper", {"axis": "z", "factor": 0.65})]
        if lv["bev"]:
            cd.append(bevel(max(f, 0.08 * ch), 1))
        bp.add(PartSpec("canopy", "canopy", "body", "glass", {"type": "box", "size": [cw, cl, ch]},
                        attach="top_face_sunk", details=cd, world=T(0, cy, zc - 0.18 * ch)))
    canopy_back = cy + cl / 2

    # side intake sponsons: flared rear-flank pods for a wide-stance futuristic car silhouette
    sp_y0 = 0.02 * L
    if p["sponsons"]:
        sp_l = snap(0.42 * L, 0.01)
        sp_w = snap(max(0.16 * W, 3 * f), 0.005)
        sp_h = snap(0.56 * Hb * ft, 0.005)
        sp_yc = snap(sp_y0 + 0.5 * sp_l, 0.01)
        sd = [("taper", {"axis": "y", "factor": 0.62})]
        if lv["sponson_bev"]:
            sd.append(bevel(max(f, 0.14 * min(sp_w, sp_h)), 1))
        sp_pre = T(half(sp_yc) + 0.25 * sp_w, sp_yc, zb + 0.5 * Hb - 0.48 * sp_h) @ R(0, 0, 180 - alpha)
        bp.add(PartSpec("sponsons", "sponson", "body", "trim",
                        {"type": "box", "size": [sp_w, sp_l, sp_h]},
                        attach="side_face_sunk", pre=sp_pre, details=sd, mirror_ops=["x"], world=np.eye(4)))

    # tail fins: tapered, swept and canted outward (tilted), mirror pair at the tail
    fh = snap(p["fin_h"] * Hb, 0.01)
    fc = snap(p["fin_c"] * L, 0.01)
    fy = L / 2 - 0.5 * fc - 0.03 * L
    fx = snap(p["fin_x"] * W, 0.01)
    fin_taper = 0.55
    fin_t = snap(max(p["fin_t"], 2.0 * f / fin_taper), 0.005)
    fd = [("taper", {"axis": "z", "factor": fin_taper})]
    fin_pre = T(fx, fy, top(fy) - 0.28 * Hb) @ R(p["fin_sweep"], p["fin_cant"], 0)
    bp.add(PartSpec("fins", "fin", "body", "accent", {"type": "box", "size": [fin_t, fc, fh + 0.28 * Hb]},
                    attach="top_face_sunk", pre=fin_pre, details=fd, mirror_ops=["x"], world=np.eye(4)))

    # rear-deck vent slats between canopy and tail (follow sloping top)
    deck0 = canopy_back + 0.03 * L
    deck1 = L / 2 - 0.06 * L
    n = min(lv["vents"], 32)
    if deck1 - deck0 > 0.10 * L and n:
        pitch = (deck1 - deck0) / (n + 0.5)
        vw = snap(min(0.46 * W * s(deck0), 2.0 * (fx - 0.1 * W)), 0.01)
        vd = max(f, snap(0.48 * pitch, 0.005))
        vh = max(0.04, snap(0.09 * Hb, 0.005))
        if pitch > 2.2 * f and vw >= 3 * f:
            y0 = deck0 + 0.4 * pitch
            bp.add(PartSpec("vents", "vent", "body", "dark", {"type": "box", "size": [vw, vd, vh]},
                            attach="top_face_sunk", pre=T(0, y0, top(y0) - 0.55 * vh),
                            arrays=[{"mode": "linear", "count": n, "offset": [0.0, pitch, slope * pitch]}],
                            world=np.eye(4)))

    # side vents along forward flanks (ahead of the sponsons so they never overlap)
    vy0, vy1 = -L / 2 + 0.10 * L, (sp_y0 - 0.05 * L) if p["sponsons"] else (L / 2 - 0.12 * L)
    if p["side_vents"] and vy1 - vy0 > 0.12 * L:
        ns = min(lv["svents"], 12)
        pitch = (vy1 - vy0) / ns
        sd = max(0.05, snap(0.07 * W, 0.005))
        sl = max(2 * f, snap(0.45 * pitch, 0.005))
        sh = snap(0.36 * Hb * ft, 0.005)
        if pitch > 2.2 * f:
            ya = vy0 + 0.5 * pitch
            bp.add(PartSpec("side_vents", "vent", "body", "dark", {"type": "box", "size": [sd, sl, sh]},
                            attach="side_face_sunk", pre=T(half(ya), ya, zb + 0.5 * Hb - 0.5 * sh) @ R(0, 0, -alpha),
                            arrays=[{"mode": "linear", "count": ns, "offset": [flank * pitch, pitch, 0.0]}],
                            mirror_ops=["x"], world=np.eye(4)))

    # nose splitter plate and head / tail light bars (small glow colour)
    if p["splitter"]:
        sw = snap(0.92 * W * ft, 0.01)
        bp.add(PartSpec("splitter", "splitter", "body", "trim",
                        {"type": "box", "size": [sw, 0.18 * Hb + 0.10, max(0.04, snap(0.08 * Hb, 0.005))]},
                        attach="front_underside_sunk", world=T(0, -L / 2 - 0.02, bot(-L / 2) + 0.01)))
    if p["lights"]:
        lw = snap(0.64 * W * ft, 0.01)
        lh = max(0.04, snap(0.09 * Hb * ft, 0.005))
        ld = 0.055
        bp.add(PartSpec("headlight", "light", "body", "glow", {"type": "box", "size": [lw, ld, lh]},
                        attach="front_face_sunk", world=T(0, -L / 2 - 0.028 + ld / 2, zb + 0.5 * Hb - 0.5 * lh)))
        bp.add(PartSpec("taillight", "light", "body", "accent", {"type": "box", "size": [snap(0.46 * W, 0.01), ld, lh]},
                        attach="rear_face_sunk", world=T(0, L / 2 + 0.028 - ld / 2, zb + 0.34 * Hb)))

    # rear thruster nozzles (+ glow cores): twin cylindrical exhausts at the tail (hierarchy + optional extrude)
    if p["thrusters"]:
        dt = snap(min(0.24 * W, 0.56 * Hb), 0.005)
        lt = snap(0.07 * L, 0.01)
        xt = snap(0.26 * W, 0.01)
        zt = zb + 0.58 * Hb
        td = [("taper", {"axis": "z", "factor": 0.85})]
        if lv["recess"] and 0.14 * dt >= 1.5 * f:
            td.append(("extrude", {"faces": "top", "distance": -round(max(f, 0.08 * lt), 4),
                                   "inset": round(0.16 * dt, 4)}))
        bp.add(PartSpec("thrusters", "thruster", "body", "dark",
                        {"type": "cyl", "segments": lv["pad_seg"], "size": [dt, dt, lt]},
                        attach="rear_face_sunk", details=td,
                        world=T(xt, L / 2 - 0.4 * lt, zt) @ R(-90, 0, 0), part_mirror="x"))
        dg = snap(0.62 * dt * 0.85, 0.005)
        tg = max(2 * f, snap(0.03 * L, 0.005))
        bp.add(PartSpec("thruster_glow", "glow", "thrusters", "glow",
                        {"type": "cyl", "segments": lv["pad_seg"], "size": [dg, dg, tg]},
                        attach="nozzle_core", world=T(xt, L / 2 + 0.52 * lt - 0.5 * tg, zt) @ R(-90, 0, 0)))

    # low-profile hover pads (+ glow discs) near the corners: part-level mirror pairs, each with a glow child
    dp = p["pad_d"]
    seg = lv["pad_seg"]
    yf, yr = snap(-0.30 * L, 0.01), snap(0.30 * L, 0.01)
    layout = {2: [("rear", p["pad_x"], yr, True)], 3: [("front", 0.0, yf, False), ("rear", p["pad_x"], yr, True)],
              4: [("front", p["pad_x"], yf, True), ("rear", p["pad_x"], yr, True)]}[p["pads"]]
    tg = max(2 * f, snap(0.18 * hh, 0.005))
    for tag, xr, y, pair in layout:
        x = snap(xr * half(y), 0.01) if pair else 0.0
        dpl = snap(min(dp, 1.45 * x) if pair else min(dp, 1.35 * half(y)), 0.005)
        gd = snap(p["glow_size"] * dpl, 0.005)
        hp = snap(bot(y) + 0.30 * Hb, 0.01)
        z_pad = snap(0.35 * tg, 0.005)
        name = f"pad_{tag}"
        pd = [("taper", {"axis": "z", "factor": 0.82})]
        if lv["pad_bev"]:
            pd.append(bevel(max(f, 0.08 * dpl), 1, "top_ring"))
        bp.add(PartSpec(name, "hover_pad", "body", "trim", {"type": "cyl", "segments": seg, "size": [dpl, dpl, hp]},
                        attach="underside_sunk", details=pd, world=T(x, y, z_pad),
                        part_mirror="x" if pair else "none"))
        bp.add(PartSpec(name + "_glow", "glow", name, "glow", {"type": "cyl", "segments": seg, "size": [gd, gd, tg]},
                        attach="pad_bottom_sunk", world=T(x, y, z_pad - 0.6 * tg), part_mirror="none"))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    return run_sampler(lambda _: _params(rng, budget, preset), _blueprint, budget, LEVELS, START[budget], cfg)
