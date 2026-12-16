"""lunar_lander (scifi_vehicles, held-out): octagonal descent stage with thruster bell, 3-4 splayed landing legs
(20-45 deg) with diagonal open-frame braces and foot pads in a radial ring, stacked ascent cabin with dome and
collar torus, 4 radial RCS thruster quads, tilted parabolic dish with feed horn, and thin whip antennas. 3-8 m.

Tree: descent_stage -> (descent_bell, stage_rim, legs -> (leg_braces, foot_pads),
      ascent_cabin -> (cabin_collar, cabin_dome, rcs_quads, antennas,
      dish_arm -> dish -> (dish_rim, dish_feed -> feed_bulb))).
"""
import numpy as np

from ..grammar import (Blueprint, PartSpec, R, T, apothem, chance, draw, feature_floor, fit_budget,
                       snap, snap_angle)
from ..parts_scifi_b import (ball_res, bevel_op, cuts, ensure_palette, fit, palette, strut_between,
                             torus_thickness, unique_colour)

KIND = "lunar_lander"
FAMILY = "scifi_vehicles"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "thin", "axisym", "open_frame", "hierarchy")

BASE = {
    "foil": "#D4AF37",
    "cabin": "#E2E8F0",
    "metal": "#94A3B8",
    "dark": "#1E293B",
    "dish": "#CBD5E1",
    "feed": "#E11D48",
}
FOIL_TONES = ("#D4AF37", "#C29B38", "#CBD5E1", "#94A3B8", "#B48327")
CABIN_TONES = ("#E2E8F0", "#CBD5E1", "#F8FAFC", "#94A3B8", "#E5E7EB")

LEVELS = [
    {"seg": 8, "pad_seg": 8, "rim_min": 3, "ball": (8, 4), "s_cuts": 0, "bevel": 0, "recess": False},
    {"seg": 8, "pad_seg": 8, "rim_min": 4, "ball": (8, 4), "s_cuts": 0, "bevel": 1, "recess": True},
    {"seg": 12, "pad_seg": 8, "rim_min": 4, "ball": (12, 6), "s_cuts": 1, "bevel": 1, "recess": True},
    {"seg": 14, "pad_seg": 8, "rim_min": 4, "ball": (12, 8), "s_cuts": 1, "bevel": 2, "recess": True},
    {"seg": 16, "pad_seg": 8, "rim_min": 6, "ball": (16, 12), "s_cuts": 1, "bevel": 2, "recess": True},
    {"seg": 16, "pad_seg": 10, "leg_seg": 6, "rim_min": 6, "ball": (16, 14), "s_cuts": 2, "bevel": 2, "recess": True},
    {"seg": 16, "pad_seg": 10, "leg_seg": 6, "rim_min": 8, "ball": (16, 16), "s_cuts": 2, "bevel": 2, "recess": True},
    {"seg": 16, "pad_seg": 12, "leg_seg": 8, "rim_min": 8, "ball": (16, 16), "s_cuts": 3, "bevel": 2, "recess": True},
]
START = {"small": 0, "medium": 5}


def _params(rng, budget, preset):
    p = {}
    p["S"] = snap(draw(rng, preset, 4.8, 3.2, 7.6), 0.1)
    if preset == "plain":
        p["n_legs"] = 4
        p["splay"] = 30.0
        p["dish_tilt"] = 30.0
        p["whip_tilt"] = 22.5
    elif preset == "hard":
        p["n_legs"] = int(rng.choice([3, 4], p=[0.20, 0.80]))
        p["splay"] = snap_angle(float(rng.uniform(22.5, 45.0)))
        p["dish_tilt"] = snap_angle(float(rng.uniform(15.0, 45.0)))
        p["whip_tilt"] = snap_angle(float(rng.uniform(15.0, 37.5)))
    else:
        p["n_legs"] = int(rng.choice([3, 4]))
        p["splay"] = snap_angle(float(rng.uniform(22.5, 45.0)))
        p["dish_tilt"] = snap_angle(float(rng.uniform(15.0, 45.0)))
        p["whip_tilt"] = snap_angle(float(rng.uniform(15.0, 37.5)))

    p["stg_w_r"] = draw(rng, preset, 0.44, 0.36, 0.52)
    p["stg_h_r"] = draw(rng, preset, 0.24, 0.19, 0.30)
    p["z_stg_r"] = draw(rng, preset, 0.24, 0.18, 0.32)
    p["cab_w_r"] = draw(rng, preset, 0.72, 0.60, 0.84)
    p["cab_h_r"] = draw(rng, preset, 1.05, 0.82, 1.32)
    p["dish_r"] = draw(rng, preset, 0.38, 0.30, 0.46)
    p["thin_scale"] = float(rng.uniform(0.008, 0.015)) if preset == "hard" else draw(rng, preset, 0.013, 0.009, 0.017)

    c = palette(rng, BASE, preset, 0.1)
    if preset != "plain":
        c["foil"] = palette(rng, {"f": str(rng.choice(FOIL_TONES))}, preset, 0.06)["f"]
        c["cabin"] = palette(rng, {"c": str(rng.choice(CABIN_TONES))}, preset, 0.06)["c"]
    used = ["foil", "cabin", "metal", "dark", "dish", "feed"]
    if preset == "hard":
        c["dish"] = c["cabin"]
    ensure_palette(c, used, (("dish", "cabin"), ("metal", "cabin"), ("dark", "metal")))
    if preset == "hard":
        unique_colour(c, "feed", used, BASE["feed"])
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    S = p["S"]
    n_legs = p["n_legs"]
    splay = p["splay"]
    d_stg = snap(S * p["stg_w_r"], 0.01)
    h_stg = snap(S * p["stg_h_r"], 0.01)
    z_stg = snap(S * p["z_stg_r"], 0.01)
    d_cab = snap(d_stg * p["cab_w_r"], 0.01)
    h_cab = snap(h_stg * p["cab_h_r"], 0.01)

    r_top = snap(0.42 * d_stg, 0.005)
    z_leg_top = snap(z_stg + 0.64 * h_stg, 0.005)
    r_foot = snap(r_top + z_leg_top * np.tan(np.radians(splay)), 0.005)
    span_xy = max(d_stg, 2.0 * (r_foot + 0.14 * d_stg))
    diag = float(np.linalg.norm([span_xy, span_xy, z_stg + h_stg + h_cab + 0.35 * S]))
    f = feature_floor(diag)
    gap_z = max(0.012, 2.2 * f)
    thin_t = snap(max(p["thin_scale"] * diag, 1.35 * f), 0.001)
    if 0.017 * diag > 1.35 * f:
        thin_t = min(thin_t, snap(0.016 * diag, 0.001))

    bp = Blueprint(KIND, budget, p["colours"])

    # 1. Octagonal descent stage (8-seg cyl rotated 22.5 deg so flats align cleanly with 4 radial legs)
    ap_stg = apothem(0.5 * d_stg, 8)
    sdet = bevel_op("top_ring", max(f, 0.10 * h_stg), h_stg, f, 1) if lv["bevel"] else []
    sc = min(lv["s_cuts"], max(0, int(h_stg / (3.0 * f)) - 1))
    sdet += cuts("z", sc, lo=0.14, hi=0.82)
    bp.add(PartSpec("descent_stage", "descent_stage", None, "foil",
                    {"type": "cyl", "segments": 8, "size": [d_stg, d_stg, h_stg]},
                    attach="ground_on_legs", details=sdet, world=T(0, 0, z_stg) @ R(0, 0, 22.5)))

    # Torus ring collar at top waist of descent stage
    h_srim = snap(max(0.18 * h_stg, 3.0 * f), 0.004)
    d_srim = snap(min(d_stg + 0.45 * h_srim, 1.06 * d_stg), 0.004)
    bp.add(PartSpec("stage_rim", "flange", "descent_stage", "metal",
                    {"type": "torus", "segments": lv["seg"], "minor_segments": lv["rim_min"],
                     "thickness": torus_thickness(0.84), "size": [d_srim, d_srim, h_srim]},
                    attach="stage_waist", world=T(0, 0, z_stg + 0.78 * h_stg)))

    # 2. Aft descent engine bell beneath descent_stage
    h_bell = snap(min(0.64 * z_stg, max(0.45 * h_stg, 4.0 * f)), 0.005)
    d_bell = snap(0.44 * d_stg, 0.005)
    sink_b = min(0.24 * h_bell, 0.22 * h_stg)
    bdet = [("taper", {"axis": "z", "factor": 0.54})]
    if lv["recess"]:
        rec_b = round(0.36 * h_bell, 4)
        min_ib = 0.5 * (rec_b / h_bell) * (1.0 - 0.54) * d_bell + max(0.03 * d_bell, 2.0 * f)
        ins_b = fit(max(min_ib, 0.16 * d_bell), d_bell, f)
        if ins_b and 0.5 * d_bell - ins_b >= 2.0 * f:
            bdet.append(("extrude", {"faces": "bottom", "distance": -rec_b, "inset": ins_b}))
    bp.add(PartSpec("descent_bell", "thruster", "descent_stage", "dark",
                    {"type": "cyl", "segments": lv["seg"], "size": [d_bell, d_bell, h_bell]},
                    attach="under_stage", details=bdet, world=T(0, 0, z_stg - h_bell + sink_b)))

    # 3. Radial splayed landing gear (3-4 legs + diagonal open-frame braces + foot pads on ground)
    leg_yaw = 45.0 if n_legs == 4 else 0.0
    rot_leg = R(0, 0, leg_yaw)
    radial = [{"mode": "radial", "count": n_legs, "axis": "z", "angle": 360}]

    d_leg = snap(max(0.036 * S, 3.0 * f), 0.003)
    d_pad = snap(max(0.18 * d_stg, 2.2 * d_leg, 4.0 * f), 0.005)
    h_pad = snap(max(0.12 * d_pad, 2.8 * f), 0.004)
    # Clamp pad diameter so adjacent pads stay apart cleanly
    max_pad = snap(1.6 * r_foot * np.sin(np.pi / n_legs) - max(0.04 * S, 3.0 * f), 0.005)
    d_pad = min(d_pad, max(max_pad, snap(4.0 * f, 0.005)))

    P_top = np.array([0.84 * ap_stg, 0.0, z_leg_top], dtype=float)
    r_foot = snap(P_top[0] + (z_leg_top - 0.45 * h_pad) * np.tan(np.radians(splay)), 0.005)
    P_bot = np.array([r_foot, 0.0, 0.45 * h_pad], dtype=float)

    leg_seg = lv.get("leg_seg", 6)
    leg_len, leg_pre = strut_between(P_top, P_bot, d_leg, sink=0.04 * d_stg)
    bp.add(PartSpec("legs", "strut", "descent_stage", "metal",
                    {"type": "cyl", "segments": leg_seg, "size": [d_leg, d_leg, leg_len]},
                    attach="leg_ring", pre=leg_pre, arrays=list(radial), world=rot_leg))

    # Diagonal inner brace forming open triangular landing truss (open_frame)
    P_mid = 0.34 * P_top + 0.66 * P_bot
    P_in = np.array([0.82 * ap_stg, 0.0, z_stg + 0.14 * h_stg], dtype=float)
    d_brace = snap(max(0.68 * d_leg, 2.5 * f), 0.003)
    br_len, br_pre = strut_between(P_in, P_mid, d_brace, sink=0.02 * d_stg)
    bp.add(PartSpec("leg_braces", "strut", "legs", "metal",
                    {"type": "cyl", "segments": leg_seg, "size": [d_brace, d_brace, br_len]},
                    attach="leg_truss", pre=br_pre, arrays=list(radial), world=rot_leg))

    # Ground foot pads at radial tips (z = 0)
    pdet = [("taper", {"axis": "z", "factor": 0.72})]
    bp.add(PartSpec("foot_pads", "foot_pad", "legs", "foil",
                    {"type": "cyl", "segments": lv["pad_seg"], "size": [d_pad, d_pad, h_pad]},
                    attach="ground_pads", pre=T(r_foot, 0.0, 0.0), details=pdet,
                    arrays=list(radial), world=rot_leg))

    # 4. Ascent cabin stacked on top of descent_stage + collar torus + pressure dome
    z_cab = z_stg + h_stg
    cab_det = [("taper", {"axis": "z", "factor": 0.84})]
    if lv["bevel"]:
        cab_det += bevel_op("top_ring", max(f, 0.14 * h_cab), h_cab, f, min(lv["bevel"], 2))
    cc = min(lv["s_cuts"], max(0, int(h_cab / (3.0 * f)) - 1))
    cab_det += cuts("z", cc, lo=0.14, hi=0.80)
    bp.add(PartSpec("ascent_cabin", "ascent_cabin", "descent_stage", "cabin",
                    {"type": "cyl", "segments": lv["seg"], "size": [d_cab, d_cab, h_cab]},
                    attach="top_face", details=cab_det, world=T(0, 0, z_cab)))

    h_ccol = snap(max(0.18 * h_cab, 3.0 * f), 0.004)
    d_ccol = snap(min(0.95 * d_cab + 0.45 * h_ccol, 1.02 * d_cab), 0.004)
    bp.add(PartSpec("cabin_collar", "flange", "ascent_cabin", "dark",
                    {"type": "torus", "segments": lv["seg"], "minor_segments": lv["rim_min"],
                     "thickness": torus_thickness(0.84), "size": [d_ccol, d_ccol, h_ccol]},
                    attach="cabin_waist", world=T(0, 0, z_cab + 0.14 * h_cab)))

    bs_, br_ = lv["ball"]
    d_dome = snap(0.68 * d_cab, 0.005)
    h_dome = snap(max(0.32 * h_cab, 4.0 * f), 0.004)
    ds_, dr_ = ball_res(min(d_dome, h_dome), bs_, br_, f)
    z_cab_top = z_cab + h_cab
    bp.add(PartSpec("cabin_dome", "dome", "ascent_cabin", "metal",
                    {"type": "uvsphere", "segments": ds_, "rings": dr_, "size": [d_dome, d_dome, h_dome]},
                    attach="cabin_roof", world=T(0, 0, z_cab_top - 0.18 * h_dome)))

    # 5. Radial quad RCS thruster pods around upper ascent_cabin
    d_rcs = snap(max(0.16 * d_cab, 3.0 * f), 0.004)
    h_rcs = snap(max(0.24 * h_cab, 3.2 * f), 0.004)
    ap_cab = apothem(0.5 * d_cab * 0.90, lv["seg"])
    r_rcs = snap(ap_cab + 0.30 * d_rcs, 0.004)
    bp.add(PartSpec("rcs_quads", "thruster", "ascent_cabin", "dark",
                    {"type": "box", "size": [d_rcs, d_rcs, h_rcs]},
                    attach="cabin_side",
                    pre=T(r_rcs, 0.0, z_cab + 0.56 * h_cab),
                    details=[("taper", {"axis": "z", "factor": 0.72})],
                    arrays=[{"mode": "radial", "count": 4, "axis": "z", "angle": 360}],
                    world=R(0, 0, 45.0)))

    # 6. Tilted parabolic dish antenna + rim + feed horn + feed bulb (small_colour + hierarchy)
    d_dish = snap(max(d_cab * p["dish_r"], 4.5 * f), 0.01)
    d_arm = snap(max(0.08 * d_cab, 2.5 * f), 0.004)
    L_arm = snap(max(0.58 * h_cab, 0.85 * h_dome + 0.45 * d_dish, 4.5 * f), 0.005)
    y_dish = snap(-0.22 * d_cab, 0.004)
    arm_world = T(0, y_dish, z_cab_top - 0.14 * L_arm) @ R(-p["dish_tilt"], 0, 0)
    bp.add(PartSpec("dish_arm", "mast", "ascent_cabin", "metal",
                    {"type": "cyl", "segments": 8, "size": [d_arm, d_arm, L_arm]},
                    attach="cabin_roof", world=arm_world))

    d_dish = snap(max(d_dish, 1.8 * d_arm), 0.01)
    h_dish = snap(max(0.26 * d_dish, 3.2 * f), 0.004)
    d_dbase = snap(max(0.46 * d_dish, 1.4 * d_arm, 3.0 * f), 0.004)
    dish_world = arm_world @ T(0, 0, L_arm - 0.15 * h_dish)
    ddet = [("taper", {"axis": "z", "factor": round(d_dish / d_dbase, 4)})]
    dish_floor = h_dish
    if lv["recess"]:
        rec_d = round(0.32 * h_dish, 4)
        min_id = 0.5 * (rec_d / h_dish) * (d_dish - d_dbase) + max(0.03 * d_dish, 2.0 * f)
        ins_d = fit(max(min_id, 0.14 * d_dish), d_dish, f)
        if ins_d and 0.5 * d_dish - ins_d >= 2.0 * f:
            ddet.append(("extrude", {"faces": "top", "distance": -rec_d, "inset": ins_d}))
            dish_floor = h_dish - rec_d
    bp.add(PartSpec("dish", "dish", "dish_arm", "dish",
                    {"type": "cyl", "segments": lv["seg"], "size": [d_dbase, d_dbase, h_dish]},
                    attach="mast_tip", details=ddet, world=dish_world))

    h_drim = snap(max(0.24 * h_dish, 2.8 * f), 0.004)
    d_drim = snap(min(d_dish + 0.6 * h_drim, 1.08 * d_dish), 0.004)
    bp.add(PartSpec("dish_rim", "rim", "dish", "metal",
                    {"type": "torus", "segments": lv["seg"], "minor_segments": lv["rim_min"],
                     "thickness": torus_thickness(0.84), "size": [d_drim, d_drim, h_drim]},
                    attach="dish_rim", world=dish_world @ T(0, 0, h_dish - 0.65 * h_drim)))

    d_horn = snap(max(0.11 * d_dish, 2.5 * f), 0.004)
    L_horn = snap(max(0.95 * h_dish, 3.5 * f), 0.004)
    z_horn = dish_floor - 0.25 * (dish_floor if lv["recess"] else 0.5 * h_dish)
    bp.add(PartSpec("dish_feed", "feed_horn", "dish", "metal",
                    {"type": "cone", "segments": 8, "size": [d_horn, d_horn, L_horn]},
                    attach="dish_center", world=dish_world @ T(0, 0, z_horn)))

    d_bulb = snap(max(2.0 * d_horn, 3.2 * f), 0.004)
    fb_s, fb_r = ball_res(d_bulb, bs_, max(4, br_ - 2), f)
    bp.add(PartSpec("feed_bulb", "feed_tip", "dish_feed", "feed",
                    {"type": "uvsphere", "segments": fb_s, "rings": fb_r, "size": [d_bulb, d_bulb, d_bulb]},
                    attach="horn_tip", world=dish_world @ T(0, 0, z_horn + L_horn - 0.35 * d_bulb)))

    # 7. Symmetric thin whip antennas on rear-top of ascent_cabin (thin + tilted)
    L_ant = snap(max(0.65 * h_cab, 0.16 * S), 0.01)
    x_ant = snap(0.28 * d_cab, 0.004)
    y_ant = snap(0.18 * d_cab, 0.004)
    bp.add(PartSpec("antennas", "antenna", "ascent_cabin", "metal",
                    {"type": "cyl", "segments": 6, "size": [thin_t, thin_t, L_ant]},
                    attach="cabin_roof",
                    pre=T(x_ant, y_ant, z_cab_top - 0.18 * L_ant) @ R(-p["whip_tilt"], 15.0, 0),
                    mirror_ops=["x"], world=np.eye(4)))

    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
