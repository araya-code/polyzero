"""hover_bike (scifi_vehicles): slim speeder bike with a tapered body, angled front cowl, saddle seat, steering
stem + swept handlebars, twin forward outrigger booms with thin tilted steering vanes, 1 or 2 rear thruster pods
with glowing cores, tilted rear stabilizer fins, and (in small) a ventral hover pod and headlight. 2-4 m long.

Tree: body -> cowl -> stem -> handlebars; body -> booms -> vanes; body -> seat, fins, thrusters -> thruster_glow
(plus repulsor -> repulsor_glow and headlight in small). Built part count <= 12 in tiny, <= 24 in small.

Flush rule: cowl, seat, booms, fins, thrusters and repulsor sink cleanly with offset planes; steering vanes are
thinner than the boom ends they mount to; glow discs are smaller than their pods.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, snap
from ..parts_scifi_a import bevel, cuts, decorrelate, jitter_all, run_sampler

KIND = "hover_bike"
FAMILY = "scifi_vehicles"
BUDGETS = ("tiny", "small")
TAGS = ("tilted", "thin", "hierarchy")

BASE = {"hull": "#C9CED6", "accent": "#C0392B", "dark": "#2B2D42", "metal": "#7D8491", "glow": "#FFB347",
        "seat": "#3A3D45"}

LEVELS = [
    {"seg": sg, "cuts": c, "bev": bv, "seat_bev": sb, "recess": rc}
    for sg, c, bv, sb, rc in [
        (6, 0, 0, False, False),
        (6, 0, 1, False, False),
        (8, 1, 1, False, False),
        (8, 2, 1, True, True),
        (10, 3, 1, True, True),
        (12, 4, 2, True, True),
        (14, 6, 2, True, True),
        (16, 10, 2, True, True),
        (16, 15, 2, True, True),
        (16, 22, 2, True, True),
    ]]
START = {"tiny": 0, "small": 4}


def _params(rng, budget, preset):
    decorrelate(rng, preset)
    p = {}
    p["L"] = snap(draw(rng, preset, 3.0, 2.0, 4.0), 0.05)
    p["W"] = snap(p["L"] * draw(rng, preset, 0.16, 0.12, 0.21), 0.01)
    p["Hb"] = snap(p["L"] * draw(rng, preset, 0.14, 0.11, 0.19), 0.01)
    p["taper"] = draw(rng, preset, 0.62, 0.48, 0.78)
    p["cowl_tilt"] = snap(float(rng.uniform(16.0, 34.0)) if preset != "plain" else 24.0, 0.5)
    p["bar_sweep"] = snap(float(rng.uniform(18.0, 36.0)) if preset != "plain" else 24.0, 0.5)
    p["vane_cant"] = snap(float(rng.uniform(15.0, 42.0)) if preset != "plain" else 25.0, 0.5)
    p["fin_cant"] = snap(float(rng.uniform(22.0, 48.0)) if preset != "plain" else 34.0, 0.5)
    p["fin_sweep"] = 12.0 if preset == "plain" else float(rng.choice([8.0, 14.0, 20.0]))
    p["boom_l"] = draw(rng, preset, 0.28, 0.20, 0.38)                # extension ahead of body nose, x L
    p["thrusters"] = draw_int(rng, preset, 2, 1, 2)
    p["thin_scale"] = 0.75 if preset == "hard" else 1.0
    colours = jitter_all(rng, preset, BASE, 0.1)
    if preset != "plain" and chance(rng, 0.35):
        colours["hull"], colours["accent"] = colours["accent"], colours["hull"]
    if preset == "hard" or (preset == "varied" and chance(rng, 0.4)):
        colours["metal"] = colours["dark"]
    p["colours"] = colours
    return p


def _blueprint(p, budget, lv):
    L, W, Hb, ft = p["L"], p["W"], p["Hb"], p["taper"]
    bl = snap(p["boom_l"] * L, 0.01)
    L_body = snap(L - bl * 0.85, 0.01)
    diag = float(np.linalg.norm([W * 2.2, L, Hb * 2.5]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])

    zb = snap(max(0.45 * Hb, 0.14), 0.005)
    y_body = snap(0.42 * bl, 0.01)                  # shift body back so booms+vanes reach -L/2

    def s(y_loc):                                   # y_loc in [-L_body/2, +L_body/2]
        return ft + (1.0 - ft) * (y_loc + L_body / 2) / L_body

    def top(y_loc):
        return zb + Hb / 2 * (1.0 + s(y_loc))

    def half(y_loc):
        return W * s(y_loc) / 2

    # Body: tapered toward the front (-Y)
    bdet = [("taper", {"axis": "y", "factor": round(ft, 4)})]
    if lv["bev"]:
        bdet.append(bevel(max(f, snap(0.11 * Hb * ft, 0.005)), lv["bev"]))
    bdet += cuts(lv["cuts"], "y")
    bp.add(PartSpec("body", "body", None, "hull", {"type": "box", "size": [W, L_body, Hb]},
                    attach="ground", details=bdet, world=T(0, y_body, zb) @ R(0, 0, 180)))

    # Angled front cowl (tilted)
    cw = snap(0.92 * W * s(-0.22 * L_body), 0.01)
    cl = snap(0.28 * L_body, 0.01)
    ch = snap(0.56 * Hb, 0.01)
    yc_loc = -0.22 * L_body
    yc = y_body + yc_loc
    zc = top(yc_loc)
    cd = [("taper", {"axis": "y", "factor": 0.72})]
    if lv["bev"]:
        cd.append(bevel(max(f, snap(0.12 * ch, 0.005)), 1))
    cowl_frame = T(0, yc, zc - 0.18 * ch) @ R(-p["cowl_tilt"], 0, 0)
    bp.add(PartSpec("cowl", "fairing", "body", "accent", {"type": "box", "size": [cw, cl, ch]},
                    attach="front_top_sunk", details=cd, world=cowl_frame))

    # Saddle seat on upper mid-rear deck
    sw = snap(0.76 * W * s(0.15 * L_body), 0.01)
    sl = snap(0.32 * L_body, 0.01)
    sh = snap(0.32 * Hb, 0.01)
    ys_loc = 0.12 * L_body
    sdet = [("taper", {"axis": "z", "factor": 0.78})]
    if lv["seat_bev"]:
        sdet.append(bevel(max(f, snap(0.14 * sh, 0.005)), 1))
    bp.add(PartSpec("seat", "seat", "body", "seat", {"type": "box", "size": [sw, sl, sh]},
                    attach="top_face_sunk", details=sdet, world=T(0, y_body + ys_loc, top(ys_loc) - 0.2 * sh)))

    # Steering stem (child of cowl) -> swept handlebars (depth_2)
    dst = snap(max(0.22 * W, 3.0 * f), 0.005)
    hst = snap(0.55 * Hb, 0.01)
    cowl_anchor = cowl_frame @ np.array([0.0, 0.05 * cl, 0.65 * ch, 1.0])
    stem_pose = T(cowl_anchor[0], cowl_anchor[1], cowl_anchor[2]) @ R(-p["cowl_tilt"] - 10.0, 0, 0)
    bp.add(PartSpec("stem", "stem", "cowl", "dark", {"type": "cyl", "segments": 6, "size": [dst, dst, hst]},
                    attach="cowl_top_sunk", world=stem_pose))
    hbar_w = snap(0.95 * W + 0.16 * L, 0.01)
    hbar_d = snap(max(0.11 * W, 2.4 * f), 0.005)
    hl = snap(0.52 * hbar_w, 0.01)
    stem_tip = stem_pose @ np.array([0.0, 0.0, 0.88 * hst, 1.0])
    # Anchor inner end inside the stem radius (x_in > 0 so mirror_ops=["x"] copies never cross x=0)
    x_in = 0.34 * dst
    bar_pre = (T(x_in, stem_tip[1], stem_tip[2] - 0.5 * hbar_d)
               @ R(0, -8.0, -p["bar_sweep"])
               @ T(0.5 * hl, 0.0, 0.0))
    bp.add(PartSpec("handlebars", "handlebar", "stem", "metal",
                    {"type": "box", "size": [hl, hbar_d, hbar_d]},
                    attach="stem_top", pre=bar_pre, mirror_ops=["x"], world=np.eye(4)))

    # Twin forward outrigger booms -> thin tilted front steering vanes (depth_2, thin, tilted)
    tb = snap(max(0.16 * W, 2.5 * f), 0.005)
    boom_len = snap(bl + 0.26 * L_body, 0.01)
    xb = snap(0.68 * half(-0.38 * L_body), 0.01)
    yb_ctr = y_body - 0.35 * L_body - 0.5 * bl
    zb_b = zb + 0.42 * Hb
    bp.add(PartSpec("booms", "boom", "body", "metal", {"type": "box", "size": [tb, boom_len, tb]},
                    attach="nose_flank_sunk", pre=T(xb, yb_ctr, zb_b), mirror_ops=["x"], world=np.eye(4)))

    tv = snap(max(0.014 * L * p["thin_scale"], 2.3 * f), 0.002)   # < 0.02 * diag -> thin!
    vl = snap(0.14 * L, 0.01)
    vh = snap(0.13 * L, 0.01)
    y_vane = yb_ctr - 0.48 * boom_len + 0.4 * vl
    bp.add(PartSpec("vanes", "vane", "booms", "accent", {"type": "box", "size": [tv, vl, vh]},
                    attach="boom_tip_sunk",
                    pre=T(xb + 0.35 * tb, y_vane, zb_b + 0.3 * tb) @ R(12.0, p["vane_cant"], 0),
                    mirror_ops=["x"], world=np.eye(4)))

    # Tilted rear stabilizer fins (thin + tilted)
    tf = 0.58
    t_fin = snap(max(0.014 * L * p["thin_scale"], 2.2 * f / tf), 0.002)
    fc = snap(0.16 * L, 0.01)
    fh = snap(0.16 * L, 0.01)
    fy = y_body + 0.5 * L_body - 0.55 * fc
    xf = snap(0.62 * half(0.35 * L_body), 0.01)
    bp.add(PartSpec("fins", "fin", "body", "accent", {"type": "box", "size": [t_fin, fc, fh]},
                    attach="tail_top_sunk",
                    pre=T(xf, fy, top(0.35 * L_body) - 0.32 * Hb) @ R(p["fin_sweep"], p["fin_cant"], 0),
                    details=[("taper", {"axis": "z", "factor": tf})],
                    mirror_ops=["x"], world=np.eye(4)))

    # 1 or 2 rear thruster pods + glowing exhaust cores
    dt = snap(max(0.45 * Hb if p["thrusters"] == 2 else 0.72 * Hb, 3.0 * f), 0.005)
    lt = snap(0.24 * L, 0.01)
    yt = y_body + 0.5 * L_body - 0.25 * lt
    zt = zb + 0.46 * Hb
    td = [("taper", {"axis": "z", "factor": 0.84})]
    if lv["recess"] and 0.14 * dt >= 1.5 * f:
        td.append(("extrude", {"faces": "top", "distance": -round(max(f, 0.08 * lt), 4),
                               "inset": round(0.16 * dt, 4)}))
    tg = snap(max(0.18 * lt, 2.4 * f), 0.005)
    yg = yt + 0.88 * lt
    if p["thrusters"] == 2:
        xt = snap(0.5 * W + 0.28 * dt, 0.01)
        bp.add(PartSpec("thrusters", "thruster", "body", "dark",
                        {"type": "cyl", "segments": lv["seg"], "size": [dt, dt, lt]},
                        attach="rear_flank_sunk", details=td,
                        world=T(xt, yt, zt) @ R(-90, 0, 0), part_mirror="x"))
        dg = snap(0.64 * dt * 0.84, 0.005)
        bp.add(PartSpec("thruster_glow", "glow", "thrusters", "glow",
                        {"type": "cyl", "segments": lv["seg"], "size": [dg, dg, tg]},
                        attach="nozzle_core",
                        world=T(xt, yg, zt) @ R(-90, 0, 0), part_mirror="none"))
    else:
        bp.add(PartSpec("thrusters", "thruster", "body", "dark",
                        {"type": "cyl", "segments": lv["seg"], "size": [dt, dt, lt]},
                        attach="rear_sunk", details=td,
                        world=T(0, yt, zt) @ R(-90, 0, 0)))
        dg = snap(0.64 * dt * 0.84, 0.005)
        bp.add(PartSpec("thruster_glow", "glow", "thrusters", "glow",
                        {"type": "cyl", "segments": lv["seg"], "size": [dg, dg, tg]},
                        attach="nozzle_core",
                        world=T(0, yg, zt) @ R(-90, 0, 0)))

    # In small budget (<= 24 parts), add ventral repulsor pad + glow & headlight bar
    if budget == "small":
        dr = snap(max(0.75 * W, 3.0 * f), 0.005)
        hr = snap(zb + 0.3 * Hb, 0.01)
        bp.add(PartSpec("repulsor", "hover_pad", "body", "dark",
                        {"type": "cyl", "segments": lv["seg"], "size": [dr, dr, hr]},
                        attach="underside_sunk", details=[("taper", {"axis": "z", "factor": 0.78})],
                        world=T(0, y_body + 0.05 * L_body, 0.02)))
        gr = snap(0.76 * dr, 0.005)
        tr = snap(max(0.025 * L, 2.2 * f), 0.005)
        bp.add(PartSpec("repulsor_glow", "glow", "repulsor", "glow",
                        {"type": "cyl", "segments": lv["seg"], "size": [gr, gr, tr]},
                        attach="pad_bottom_sunk", world=T(0, y_body + 0.05 * L_body, 0.0)))
        lw = snap(0.58 * W * ft, 0.01)
        lh = snap(max(0.14 * Hb * ft, 2.2 * f), 0.005)
        ld = snap(max(0.04, 2.2 * f), 0.005)
        bp.add(PartSpec("headlight", "light", "body", "glow", {"type": "box", "size": [lw, ld, lh]},
                        attach="front_face_sunk", world=T(0, y_body - 0.5 * L_body - 0.4 * ld, zb + 0.45 * Hb - 0.5 * lh)))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    return run_sampler(lambda _: _params(rng, budget, preset), _blueprint, budget, LEVELS, START[budget], cfg)
