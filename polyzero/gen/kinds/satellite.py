"""satellite (scifi_vehicles): box or cyl bus, 2-4 segmented solar panel wings on dual-rail open booms (twisted
15-45 deg), tilted parabolic dish antenna with feed horn, thin whip antennas, aft main thruster bell and RCS pods.
2-15 m span.

Tree: bus -> collar -> dish_arm -> dish -> dish_feed;
      bus -> booms -> solar_panels;
      bus -> (whips, thruster_main, rcs_pods, sensor_dome, bustle_pod).
"""
import numpy as np

from ..grammar import (Blueprint, PartSpec, R, T, apothem, chance, draw, draw_int, feature_floor, fit_budget,
                       snap, snap_angle)
from ..parts_scifi_b import ball_res, bevel_op, cuts, ensure_palette, fit, palette, torus_thickness, unique_colour

KIND = "satellite"
FAMILY = "scifi_vehicles"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "thin", "open_frame", "hierarchy")

BASE = {
    "bus": "#D4AF37",
    "foil": "#B48327",
    "panel": "#1D4ED8",
    "metal": "#94A3B8",
    "dark": "#1E293B",
    "feed": "#E11D48",
}
BUS_TONES = ("#D4AF37", "#CBD5E1", "#E2E8F0", "#94A3B8", "#C29B38")
PANEL_TONES = ("#1D4ED8", "#1E3A8A", "#0369A1", "#0F172A", "#1E40AF")

LEVELS = [
    {"seg": 8, "dish_seg": 8, "rim_min": 3, "dome": (8, 4), "bus_cuts": 0, "bevel": 0, "recess": False},
    {"seg": 10, "dish_seg": 10, "rim_min": 4, "dome": (8, 4), "bus_cuts": 0, "bevel": 1, "recess": True},
    {"seg": 12, "dish_seg": 12, "rim_min": 4, "dome": (12, 6), "bus_cuts": 1, "bevel": 1, "recess": True},
    {"seg": 16, "dish_seg": 16, "rim_min": 4, "dome": (12, 8), "bus_cuts": 1, "bevel": 2, "recess": True},
    {"seg": 16, "dish_seg": 16, "rim_min": 6, "dome": (16, 12), "bus_cuts": 2, "bevel": 2, "recess": True},
    {"seg": 16, "dish_seg": 16, "rim_min": 6, "dome": (16, 12), "bus_cuts": 2, "bevel": 2, "recess": True},
    {"seg": 16, "dish_seg": 16, "rim_min": 6, "dome": (16, 14), "bus_cuts": 2, "bevel": 2, "recess": True},
    {"seg": 16, "dish_seg": 16, "rim_min": 8, "dome": (16, 16), "bus_cuts": 4, "bevel": 2, "recess": True},
    {"seg": 16, "dish_seg": 16, "rim_min": 8, "dome": (16, 16), "bus_cuts": 6, "bevel": 2, "recess": True},
]
START = {"small": 0, "medium": 5}


def _params(rng, budget, preset):
    p = {}
    p["S"] = snap(draw(rng, preset, 6.4, 2.4, 14.0), 0.1)
    if preset == "plain":
        p["n_wings"] = 2
    elif preset == "hard":
        p["n_wings"] = int(rng.choice([2, 4], p=[0.6, 0.4]))
    else:
        p["n_wings"] = int(rng.choice([2, 3, 4], p=[0.5, 0.2, 0.3]))
    p["n_seg"] = draw_int(rng, preset, 3, 2, 4)
    p["bus_shape"] = "box" if preset == "plain" else str(rng.choice(["box", "cyl"]))
    p["bus_w_r"] = draw(rng, preset, 0.135, 0.105, 0.17)
    p["bus_aspect"] = draw(rng, preset, 1.55, 1.20, 2.00)

    if preset == "plain":
        p["wing_twist"] = 0.0
    elif preset == "varied":
        p["wing_twist"] = snap_angle(float(rng.uniform(0.0, 45.0)))
    else:
        p["wing_twist"] = snap_angle(float(rng.uniform(15.0, 45.0)))

    p["dish_tilt"] = 22.5 if preset == "plain" else snap_angle(float(rng.uniform(15.0, 45.0)))
    p["dish_ratio"] = draw(rng, preset, 1.15, 0.85, 1.55)
    p["whip_tilt"] = 30.0 if preset == "plain" else snap_angle(float(rng.uniform(22.5, 45.0)))
    p["thin_scale"] = float(rng.uniform(0.008, 0.015)) if preset == "hard" else draw(rng, preset, 0.013, 0.009, 0.017)

    c = palette(rng, BASE, preset, 0.1)
    if preset != "plain":
        c["bus"] = palette(rng, {"b": str(rng.choice(BUS_TONES))}, preset, 0.06)["b"]
        c["panel"] = palette(rng, {"p": str(rng.choice(PANEL_TONES))}, preset, 0.06)["p"]
    used = ["bus", "foil", "panel", "metal", "dark", "feed"]
    ensure_palette(c, used, (("foil", "bus"), ("dark", "metal")))
    if preset == "hard":
        unique_colour(c, "feed", used, BASE["feed"])
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    S = p["S"]
    w_bus = snap(min(p["bus_w_r"] * S, 2.2), 0.01)
    d_bus = snap(w_bus * (1.0 if p["bus_shape"] == "cyl" else 0.92), 0.01)
    h_bus = snap(min(p["bus_aspect"] * w_bus, 3.2), 0.01)

    x_tip = 0.5 * S
    diag = float(np.linalg.norm([S, max(d_bus, 0.3 * S), h_bus * 1.8]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])

    # 1. Central bus (box or cyl)
    if p["bus_shape"] == "cyl":
        bprim = {"type": "cyl", "segments": lv["seg"], "size": [w_bus, w_bus, h_bus]}
        ap_bus = apothem(0.5 * w_bus, lv["seg"])
        bdet = bevel_op("top_ring", max(f, 0.10 * h_bus), h_bus, f, min(max(lv["bevel"], 1), 2)) if lv["bevel"] else []
    else:
        bprim = {"type": "box", "size": [w_bus, d_bus, h_bus]}
        ap_bus = 0.5 * min(w_bus, d_bus)
        bdet = bevel_op("all", max(f, 0.08 * min(w_bus, d_bus)), min(w_bus, d_bus), f, 1) if lv["bevel"] else []
    bc = min(lv["bus_cuts"], max(0, int(h_bus / (3.0 * f)) - 1))
    bdet += cuts("z", bc, lo=0.14, hi=0.82)
    bp.add(PartSpec("bus", "bus", None, "bus", bprim, attach="ground", details=bdet, world=np.eye(4)))

    # 2. Top collar + tilted dish antenna assembly (hierarchy + small colour)
    d_col = snap(0.70 * min(w_bus, d_bus), 0.01)
    h_col = snap(max(0.16 * h_bus, 3.0 * f), 0.005)
    cdet = bevel_op("top_ring", max(f, 0.2 * h_col), h_col, f, min(max(lv["bevel"], 1), 2)) if lv["bevel"] else []
    bp.add(PartSpec("collar", "collar", "bus", "foil",
                    {"type": "cyl", "segments": lv["seg"], "size": [d_col, d_col, h_col]},
                    attach="top_face", details=cdet, world=T(0, 0, h_bus)))
    h_cring = snap(max(0.28 * h_col, 3.2 * f), 0.004)
    d_cring = snap(d_col + 0.9 * h_cring, 0.004)
    bp.add(PartSpec("collar_ring", "flange", "collar", "metal",
                    {"type": "torus", "segments": lv["seg"], "minor_segments": lv["rim_min"],
                     "thickness": torus_thickness(0.84), "size": [d_cring, d_cring, h_cring]},
                    attach="collar_ring", world=T(0, 0, h_bus + 0.35 * h_col)))

    z_col_top = h_bus + h_col
    d_arm = snap(max(0.08 * w_bus, 2.5 * f), 0.005)
    L_arm = snap(max(0.38 * h_bus, 4.0 * f), 0.01)
    sink_arm = min(0.25 * L_arm, 0.3 * h_col)
    dtilt = p["dish_tilt"]
    arm_world = T(0, 0, z_col_top) @ R(-dtilt, 0, 0) @ T(0, 0, -sink_arm)
    bp.add(PartSpec("dish_arm", "mast", "collar", "metal",
                    {"type": "cyl", "segments": 8, "size": [d_arm, d_arm, L_arm]},
                    attach="top_face_sunk", world=arm_world))

    d_dish = snap(max(p["dish_ratio"] * w_bus, 1.25 * d_col), 0.01)
    h_dish = snap(max(0.28 * d_dish, 3.5 * f), 0.005)
    d_base = snap(max(0.50 * d_dish, 1.5 * d_arm, 3.0 * f), 0.005)
    dish_world = arm_world @ T(0, 0, L_arm - 0.15 * h_dish)
    dish_det = [("taper", {"axis": "z", "factor": round(d_dish / d_base, 4)})]
    dish_floor = h_dish
    if lv["recess"]:
        rec_d = round(0.32 * h_dish, 4)
        min_ins = 0.5 * (rec_d / h_dish) * (d_dish - d_base) + max(0.04 * d_dish, 2.0 * f)
        ins_d = fit(max(min_ins, 0.14 * d_dish), d_dish, f)
        if ins_d and 0.5 * d_dish - ins_d >= 2.0 * f:
            dish_det.append(("extrude", {"faces": "top", "distance": -rec_d, "inset": ins_d}))
            dish_floor = h_dish - rec_d
    bp.add(PartSpec("dish", "dish", "dish_arm", "metal",
                    {"type": "cyl", "segments": lv["dish_seg"], "size": [d_base, d_base, h_dish]},
                    attach="mast_tip", details=dish_det, world=dish_world))

    # Torus rim around dish top edge
    h_rim = snap(max(0.26 * h_dish, (0.42 * lv["rim_min"]) * f, 2.5 * f), 0.004)
    d_rim = snap(d_dish + 1.2 * h_rim, 0.004)
    bp.add(PartSpec("dish_rim", "rim", "dish", "foil",
                    {"type": "torus", "segments": lv["dish_seg"], "minor_segments": lv["rim_min"],
                     "thickness": torus_thickness(0.84), "size": [d_rim, d_rim, h_rim]},
                    attach="dish_rim", world=dish_world @ T(0, 0, h_dish - 0.65 * h_rim)))

    d_horn = snap(max(0.08 * d_dish, 2.5 * f), 0.004)
    L_horn = snap(max(0.95 * h_dish, 3.5 * f), 0.005)
    z_horn = dish_floor - 0.25 * (dish_floor if lv["recess"] else 0.5 * h_dish)
    bp.add(PartSpec("dish_feed", "feed_horn", "dish", "metal",
                    {"type": "cone", "segments": 8, "size": [d_horn, d_horn, L_horn]},
                    attach="dish_center", world=dish_world @ T(0, 0, z_horn)))

    ds_, dr_ = lv["dome"]
    d_bulb = snap(max(2.0 * d_horn, 3.5 * f), 0.004)
    sb_, rb_ = ball_res(d_bulb, ds_, max(4, dr_ - 2), f)
    bp.add(PartSpec("feed_bulb", "feed_tip", "dish_feed", "feed",
                    {"type": "uvsphere", "segments": sb_, "rings": rb_, "size": [d_bulb, d_bulb, d_bulb]},
                    attach="horn_tip", world=dish_world @ T(0, 0, z_horn + L_horn - 0.35 * d_bulb)))

    # 3. Aft main thruster bell + 4 RCS pods
    h_thr = snap(max(0.26 * h_bus, 4.0 * f), 0.005)
    d_thr_top = snap(0.46 * min(w_bus, d_bus), 0.005)
    sink_thr = min(0.22 * h_thr, 0.15 * h_bus)
    tdet = [("taper", {"axis": "z", "factor": 0.52})]
    if lv["recess"]:
        rec_t = round(0.35 * h_thr, 4)
        min_it = 0.5 * (rec_t / h_thr) * (1.0 - 0.52) * d_thr_top + max(0.03 * d_thr_top, 2.0 * f)
        ins_t = fit(max(min_it, 0.16 * d_thr_top), d_thr_top, f)
        if ins_t and 0.5 * d_thr_top - ins_t >= 2.0 * f:
            tdet.append(("extrude", {"faces": "bottom", "distance": -rec_t, "inset": ins_t}))
    bp.add(PartSpec("thruster_main", "thruster", "bus", "dark",
                    {"type": "cyl", "segments": lv["seg"], "size": [d_thr_top, d_thr_top, h_thr]},
                    attach="bottom_sunk", details=tdet, world=T(0, 0, -h_thr + sink_thr)))
    h_tring = snap(max(0.22 * h_thr, 3.2 * f), 0.004)
    d_tring = snap(0.95 * d_thr_top + 0.4 * h_tring, 0.004)
    bp.add(PartSpec("thruster_ring", "flange", "thruster_main", "foil",
                    {"type": "torus", "segments": lv["seg"], "minor_segments": lv["rim_min"],
                     "thickness": torus_thickness(0.84), "size": [d_tring, d_tring, h_tring]},
                    attach="thruster_flange", world=T(0, 0, -h_thr + sink_thr + 0.05 * h_thr)))

    d_rcs = snap(max(0.14 * w_bus, 3.2 * f), 0.004)
    h_rcs = snap(max(0.18 * h_bus, 3.2 * f), 0.004)
    r_rcs = ap_bus + 0.25 * d_rcs
    bp.add(PartSpec("rcs_pods", "thruster", "bus", "dark",
                    {"type": "cone", "segments": 6 if lv["seg"] <= 12 else 8, "size": [d_rcs, d_rcs, h_rcs]},
                    attach="aft_skirt", pre=T(r_rcs, 0, 0.10 * h_bus) @ R(180, 0, 0),
                    arrays=[{"mode": "radial", "count": 4, "axis": "z", "angle": 360}],
                    world=R(0, 0, 45.0)))

    # 4. Compact 1-shell instrument domes on bus front/back (+Y / -Y) for medium detail
    d_dom = snap(min(0.45 * w_bus, 0.38 * h_bus), 0.005)
    t_dom = snap(max(0.30 * w_bus, 4.0 * f), 0.004)
    s_d, r_d = ball_res(min(d_dom, t_dom), ds_, dr_, f)
    bp.add(PartSpec("sensor_dome", "sensor", "bus", "foil",
                    {"type": "uvsphere", "segments": s_d, "rings": r_d, "size": [d_dom, t_dom, d_dom]},
                    attach="front_bus", world=T(0, -0.5 * d_bus - 0.1 * t_dom, 0.56 * h_bus)))
    bp.add(PartSpec("aft_pod", "equipment", "bus", "dark",
                    {"type": "uvsphere", "segments": s_d, "rings": r_d, "size": [d_dom, t_dom, d_dom]},
                    attach="rear_bus", world=T(0, 0.5 * d_bus + 0.1 * t_dom, 0.56 * h_bus)))
    d_st = snap(min(0.36 * w_bus, 0.30 * h_bus), 0.005)
    t_st = snap(max(0.26 * w_bus, 4.0 * f), 0.004)
    s_st, r_st = ball_res(min(d_st, t_st), ds_, dr_, f)
    bp.add(PartSpec("star_tracker", "sensor", "bus", "metal",
                    {"type": "uvsphere", "segments": s_st, "rings": r_st, "size": [d_st, t_st, d_st]},
                    attach="front_bus", world=T(0, -0.5 * d_bus - 0.1 * t_st, 0.18 * h_bus)))
    bp.add(PartSpec("aft_tracker", "equipment", "bus", "foil",
                    {"type": "uvsphere", "segments": s_st, "rings": r_st, "size": [d_st, t_st, d_st]},
                    attach="rear_bus", world=T(0, 0.5 * d_bus + 0.1 * t_st, 0.18 * h_bus)))

    # 5. Thin whip antennas on top rear corners of bus (thin + tilted)
    thin_t = snap(max(p["thin_scale"] * diag, 1.35 * f), 0.001)
    if 0.017 * diag > 1.35 * f:
        thin_t = min(thin_t, snap(0.016 * diag, 0.001))
    d_whip = thin_t
    L_whip = snap(max(0.55 * h_bus, 0.14 * S), 0.01)
    sink_w = min(0.16 * L_whip, 0.15 * h_bus)
    x_w = snap(0.32 * w_bus, 0.004)
    y_w = snap(0.28 * d_bus, 0.004)
    bp.add(PartSpec("whips", "antenna", "bus", "metal",
                    {"type": "cyl", "segments": 6, "size": [d_whip, d_whip, L_whip]},
                    attach="top_rear_sunk",
                    pre=T(x_w, y_w, h_bus - sink_w) @ R(-p["whip_tilt"], 15.0, 0),
                    mirror_ops=["x"], world=np.eye(4)))

    # 6. Dual-rail open booms + segmented solar panels (2 wings via part_mirror="x", or 3/4 via radial array)
    n_wings = p["n_wings"]
    n_seg = p["n_seg"]
    z_wing = snap(0.48 * h_bus, 0.005)
    twist = p["wing_twist"]

    d_rail = snap(max(0.016 * S, 2.2 * f, thin_t + 1.5 * max(0.006, 1.5 * f)), 0.002)
    d_rail = min(d_rail, snap(0.22 * min(w_bus, d_bus), 0.002))
    d_rail = max(d_rail, snap(thin_t + max(0.008, 1.5 * f), 0.002))

    y_rail_des = snap(max(0.042 * S, 0.32 * d_bus), 0.004)
    max_y_bus = 0.36 * min(w_bus, d_bus) - 0.5 * d_rail
    if n_wings >= 3:
        max_y_rad = 0.78 * ap_bus * np.tan(np.pi / n_wings) - 0.5 * d_rail - max(0.012 * S, 2.0 * f)
        y_rail = snap(min(y_rail_des, max_y_bus, max_y_rad), 0.004)
        y_rail = max(y_rail, snap(0.65 * d_rail + 1.5 * f, 0.004))
        r_in_need = (y_rail + 0.5 * d_rail + max(0.012 * S, 2.0 * f)) / np.tan(np.pi / n_wings)
        r_in = snap(min(max(0.55 * ap_bus, r_in_need), 0.85 * ap_bus), 0.004)
    else:
        y_rail = snap(min(y_rail_des, max_y_bus), 0.004)
        y_rail = max(y_rail, snap(0.8 * d_rail + 2.0 * f, 0.004))
        r_in = snap(0.55 * ap_bus, 0.004)

    r_bus_out = 0.5 * max(w_bus, d_bus) + max(0.045 * S, 4.0 * f)
    gap_root = max(0.05 * S, 4.0 * f)
    gap_seg = max(0.04 * S, 3.5 * f)
    avail = x_tip - r_bus_out - gap_root - (n_seg - 1) * gap_seg
    L_seg = snap(max(avail / n_seg, 0.08 * S, 5.0 * f), 0.005)
    pitch_p = snap(L_seg + gap_seg, 0.005)
    x_p0 = snap(r_bus_out + gap_root + 0.5 * L_seg, 0.004)
    x_boom_end = x_p0 + (n_seg - 1) * pitch_p + 0.45 * L_seg
    L_boom = snap(x_boom_end - r_in, 0.005)
    W_panel = snap(2.0 * y_rail + 1.8 * d_rail, 0.004)

    boom_prim = {"type": "box", "size": [L_boom, d_rail, d_rail]}
    pan_prim = {"type": "box", "size": [L_seg, W_panel, thin_t]}

    if n_wings == 2:
        bp.add(PartSpec("booms", "boom", "bus", "metal", boom_prim, attach="side_sunk",
                        pre=T(r_in + 0.5 * L_boom, y_rail, -0.5 * d_rail),
                        mirror_ops=["y"], world=T(0, 0, z_wing) @ R(twist, 0, 0),
                        part_mirror="x"))
        bp.add(PartSpec("solar_panels", "solar_panel", "booms", "panel", pan_prim, attach="on_boom",
                        pre=T(x_p0, 0, -0.5 * thin_t),
                        arrays=[{"mode": "linear", "count": n_seg, "offset": [pitch_p, 0.0, 0.0]}],
                        world=T(0, 0, z_wing) @ R(twist, 0, 0)))
    else:
        wing_yaw = 45.0 if n_wings == 4 else 0.0
        rot_w = T(0, 0, z_wing) @ R(0, 0, wing_yaw)
        dy_rail = 2.0 * y_rail * float(np.cos(np.radians(twist)))
        dz_rail = 2.0 * y_rail * float(np.sin(np.radians(twist)))
        boom_pre = R(twist, 0, 0) @ T(r_in + 0.5 * L_boom, -y_rail, -0.5 * d_rail)
        bp.add(PartSpec("booms", "boom", "bus", "metal", boom_prim, attach="side_sunk",
                        pre=boom_pre,
                        arrays=[
                            {"mode": "linear", "count": 2, "offset": [0.0, round(dy_rail, 4), round(dz_rail, 4)]},
                            {"mode": "radial", "count": n_wings, "axis": "z", "angle": 360},
                        ],
                        world=rot_w))
        pan_pre = R(twist, 0, 0) @ T(x_p0, 0, -0.5 * thin_t)
        bp.add(PartSpec("solar_panels", "solar_panel", "booms", "panel", pan_prim, attach="on_boom",
                        pre=pan_pre,
                        arrays=[
                            {"mode": "linear", "count": n_seg, "offset": [pitch_p, 0.0, 0.0]},
                            {"mode": "radial", "count": n_wings, "axis": "z", "angle": 360},
                        ],
                        world=rot_w))

    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
