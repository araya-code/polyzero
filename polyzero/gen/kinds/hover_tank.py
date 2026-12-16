"""hover_tank (scifi_vehicles): wide armoured hull with sloped front glacis, 4 under-hull hover thruster pads,
mirrored side pods with front thruster intakes and linear skirt-plate rows, rear engine deck vents, rotating
turret with elevated main barrel (0-30 deg), muzzle brake, coaxial gun, cupola, bustle, and sensor mast. 5-12 m.

Tree: hull -> (glacis, hover_pods, vents, side_pods -> (pod_intakes, skirt_plates),
      turret_ring -> turret_collar, turret -> (mantlet, main_barrel -> (barrel_shroud, muzzle_brake),
      coaxial_gun, cupola, bustle, sensor_mast -> sensor_head -> sensor_lens)).
"""
import numpy as np

from ..grammar import (Blueprint, PartSpec, R, T, chance, draw, feature_floor, fit_budget,
                       snap, snap_angle)
from ..parts_scifi_b import (apart, ball_res, bevel_op, cuts, distinct, ensure_palette, fit,
                             palette, torus_thickness, unique_colour)

KIND = "hover_tank"
FAMILY = "scifi_vehicles"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "hierarchy")

BASE = {
    "hull": "#52606D",
    "pod": "#3E4C59",
    "turret": "#64748B",
    "dark": "#1E293B",
    "accent": "#D97706",
    "lens": "#38BDF8",
}
HULL_TONES = ("#52606D", "#4B5563", "#5C6B57", "#78716C", "#475569", "#8D99AE")
ACCENT_TONES = ("#D97706", "#E11D48", "#0EA5E9", "#10B981", "#EAB308")

LEVELS = [
    {"seg": 8, "pod_seg": 8, "cup": (8, 4), "rim_min": 3, "b_cuts": 0, "h_cuts": 0, "bevel": 0, "recess": False},
    {"seg": 10, "pod_seg": 8, "cup": (8, 4), "rim_min": 4, "b_cuts": 1, "h_cuts": 1, "bevel": 1, "recess": True},
    {"seg": 12, "pod_seg": 10, "cup": (12, 6), "rim_min": 4, "b_cuts": 1, "h_cuts": 1, "bevel": 1, "recess": True},
    {"seg": 14, "pod_seg": 12, "cup": (12, 8), "rim_min": 4, "b_cuts": 1, "h_cuts": 2, "bevel": 2, "recess": True},
    {"seg": 16, "pod_seg": 12, "cup": (16, 12), "rim_min": 6, "b_cuts": 1, "h_cuts": 2, "bevel": 2, "recess": True},
    {"seg": 16, "pod_seg": 14, "cup": (16, 14), "rim_min": 6, "b_cuts": 2, "h_cuts": 3, "bevel": 2, "recess": True},
    {"seg": 16, "pod_seg": 16, "cup": (16, 16), "rim_min": 8, "b_cuts": 2, "h_cuts": 4, "bevel": 2, "recess": True},
    {"seg": 16, "pod_seg": 16, "cup": (16, 16), "rim_min": 8, "b_cuts": 3, "h_cuts": 6, "bevel": 2, "recess": True},
]
START = {"small": 0, "medium": 5}


def _params(rng, budget, preset):
    p = {}
    p["L"] = snap(draw(rng, preset, 7.8, 5.2, 11.4), 0.1)
    p["w_hull_r"] = draw(rng, preset, 0.44, 0.36, 0.54)
    p["h_hull_r"] = draw(rng, preset, 0.145, 0.115, 0.185)
    p["d_hull_r"] = draw(rng, preset, 0.72, 0.64, 0.80)
    p["glacis_r"] = draw(rng, preset, 0.24, 0.18, 0.30)
    p["w_spon_r"] = draw(rng, preset, 0.090, 0.068, 0.118)
    p["h_hover_r"] = draw(rng, preset, 0.048, 0.036, 0.064)

    if preset == "plain":
        p["n_skirts"] = 4
        p["n_vents"] = 3
        p["turret_style"] = "faceted"
        p["elev"] = 7.5
        p["yaw"] = 0.0
        p["coaxial"] = True
        p["sensor"] = True
    else:
        p["n_skirts"] = int(rng.integers(4, 7))
        p["n_vents"] = int(rng.integers(3, 6))
        p["turret_style"] = str(rng.choice(["faceted", "hex", "rounded"]))
        p["elev"] = snap_angle(float(rng.uniform(15.0, 30.0))) if preset == "hard" else snap_angle(float(rng.uniform(0.0, 30.0)))
        p["yaw"] = snap_angle(float(rng.uniform(-30.0, 30.0)))
        p["coaxial"] = True if preset == "hard" else chance(rng, 0.75)
        p["sensor"] = True if preset != "hard" else chance(rng, 0.9)

    p["tur_w_r"] = draw(rng, preset, 0.64, 0.52, 0.76)
    p["tur_h_r"] = draw(rng, preset, 0.78, 0.64, 0.96)
    p["tur_d_r"] = draw(rng, preset, 0.40, 0.34, 0.46)
    p["barrel_len_r"] = draw(rng, preset, 0.54, 0.40, 0.70)

    c = palette(rng, BASE, preset, 0.1)
    if preset != "plain":
        c["hull"] = palette(rng, {"h": str(rng.choice(HULL_TONES))}, preset, 0.06)["h"]
        c["accent"] = palette(rng, {"a": str(rng.choice(ACCENT_TONES))}, preset, 0.06)["a"]
    used = ["hull", "pod", "turret", "dark", "accent"] + (["lens"] if p["sensor"] else [])
    if preset == "hard" and p["sensor"]:
        c["pod"] = c["hull"]
    ensure_palette(c, used, (("pod", "hull"), ("turret", "hull"), ("accent", "dark")))
    if preset == "hard" and p["sensor"]:
        unique_colour(c, "lens", used, BASE["lens"])
    elif not p["sensor"]:
        c["lens"] = c["accent"]
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    L = p["L"]
    w_hull = snap(L * p["w_hull_r"], 0.02)
    h_hull = snap(L * p["h_hull_r"], 0.01)
    d_hull = snap(L * p["d_hull_r"], 0.02)
    L_glacis = snap(d_hull * p["glacis_r"], 0.01)
    w_spon = snap(L * p["w_spon_r"], 0.01)
    h_hover = snap(L * p["h_hover_r"], 0.005)
    L_b = snap(L * p["barrel_len_r"], 0.01)
    elev = p["elev"]

    diag = float(np.linalg.norm([w_hull + 1.6 * w_spon, d_hull + L_glacis + 0.5 * L_b,
                                  h_hover + 2.0 * h_hull + 0.5 * L_b * np.sin(np.radians(elev))]))
    f = feature_floor(diag)
    gap_z = max(0.012, 2.2 * f)
    gap_xy = max(0.012, 2.2 * f)
    bp = Blueprint(KIND, budget, p["colours"])

    # 1. Wide main armoured hull
    z_hull = snap(max(h_hover, 4.0 * f), 0.005)
    z_hull_top = z_hull + h_hull
    h_det = bevel_op("top_ring", max(f, 0.10 * min(w_hull, h_hull)), min(w_hull, h_hull), f, 1) if lv["bevel"] else []
    hc = min(lv["h_cuts"], max(0, int(d_hull / (3.0 * f)) - 1))
    h_det += cuts("y", hc, lo=0.14, hi=0.86)
    bp.add(PartSpec("hull", "hull", None, "hull",
                    {"type": "box", "size": [w_hull, d_hull, h_hull]},
                    attach="ground_hover", details=h_det, world=T(0, 0, z_hull)))
    z_planes = [0.0, z_hull, z_hull_top]

    # 2. Sloped front glacis wedge (sunk cleanly into hull front, inset in X and Z to avoid flush planes)
    w_glacis = snap(min(w_hull - 2.0 * gap_xy, 0.90 * w_hull), 0.01)
    z_glacis = snap(apart(z_hull + gap_z, z_planes, gap_z), 0.004)
    h_glacis = snap(min(0.86 * h_hull, z_hull_top - gap_z - z_glacis), 0.005)
    h_glacis = max(h_glacis, snap(4.0 * f, 0.005))
    if z_glacis + h_glacis > z_hull_top - gap_z:
        z_glacis = snap(z_hull + gap_z, 0.004)
        h_glacis = snap(z_hull_top - gap_z - z_glacis, 0.004)
    sink_g = max(0.06 * d_hull, 3.0 * f)
    bp.add(PartSpec("glacis", "glacis", "hull", "hull",
                    {"type": "wedge", "size": [w_glacis, L_glacis + sink_g, h_glacis]},
                    attach="hull_front",
                    world=T(0, -0.5 * d_hull + 0.5 * sink_g - 0.5 * L_glacis, z_glacis)))
    z_planes.extend([z_glacis, z_glacis + h_glacis])

    # 3. Four under-hull hover thruster pads reaching z = 0 (mirror x & y)
    d_pad = snap(max(min(0.24 * w_hull, 0.16 * d_hull), 4.0 * f), 0.005)
    sink_pad = min(0.25 * h_hull, max(0.30 * z_hull, 2.5 * f))
    h_pad = snap(z_hull + sink_pad, 0.004)
    x_pad = snap(max(0.5 * d_pad + gap_xy, min(0.30 * w_hull, 0.48 * w_hull - 0.5 * d_pad)), 0.004)
    y_pad = snap(max(0.5 * d_pad + gap_xy, min(0.32 * d_hull, 0.46 * d_hull - 0.5 * d_pad)), 0.004)
    pdet = [("taper", {"axis": "z", "factor": 1.12})]
    if lv["recess"]:
        rec_p = round(0.28 * h_pad, 4)
        min_ip = 0.5 * (rec_p / h_pad) * 0.12 * d_pad + max(0.04 * d_pad, 2.0 * f)
        ins_p = fit(max(min_ip, 0.18 * d_pad), d_pad, f)
        if ins_p and 0.5 * d_pad - ins_p >= 2.0 * f:
            pdet.append(("extrude", {"faces": "bottom", "distance": -rec_p, "inset": ins_p}))
    bp.add(PartSpec("hover_pods", "thruster", "hull", "dark",
                    {"type": "cyl", "segments": min(lv["pod_seg"], 10), "size": [d_pad, d_pad, h_pad]},
                    attach="under_hull", pre=T(x_pad, y_pad, 0.0), details=pdet,
                    mirror_ops=["x", "y"], world=np.eye(4)))
    z_planes.append(h_pad)

    # 4. Mirrored side pods along flanks + front intakes + linear skirt-plate row
    d_spon = snap(0.82 * d_hull, 0.01)
    z_spon = snap(apart(z_hull + 1.8 * gap_z, z_planes, gap_z), 0.004)
    z_spon_top = snap(apart(z_hull_top - 1.5 * gap_z, z_planes + [z_spon], gap_z), 0.004)
    while z_spon_top > z_hull_top - gap_z and z_spon_top - z_spon > 5.0 * f:
        z_spon_top = snap(apart(z_hull_top - 2.5 * gap_z, z_planes + [z_spon], gap_z), 0.004)
        break
    h_spon = snap(max(z_spon_top - z_spon, 4.5 * f), 0.004)
    x_spon = snap(0.5 * w_hull + 0.18 * w_spon, 0.004)
    sdet = bevel_op("top_ring", max(f, 0.14 * min(w_spon, h_spon)), min(w_spon, h_spon), f, 1) if lv["bevel"] else []
    bp.add(PartSpec("side_pods", "pod", "hull", "pod",
                    {"type": "box", "size": [w_spon, d_spon, h_spon]},
                    attach="hull_side", pre=T(x_spon, 0.0, z_spon), details=sdet,
                    mirror_ops=["x"], world=np.eye(4)))
    z_planes.extend([z_spon, z_spon + h_spon])

    # Front thruster intake pods mounted on front faces of side_pods
    d_int = snap(min(0.68 * w_spon, 0.68 * h_spon), 0.004)
    d_int = max(d_int, snap(3.5 * f, 0.004))
    L_int = snap(max(0.14 * d_spon, 4.0 * f), 0.004)
    sink_int = min(0.30 * L_int, 0.20 * d_spon)
    idet = []
    if lv["recess"]:
        ins_i = fit(max(f, 0.20 * d_int), d_int, f)
        if ins_i and 0.5 * d_int - ins_i >= 2.0 * f:
            idet.append(("extrude", {"faces": "side_-y", "distance": -round(0.28 * L_int, 4), "inset": ins_i}))
    bp.add(PartSpec("pod_intakes", "intake", "side_pods", "dark",
                    {"type": "cyl", "segments": lv["pod_seg"], "size": [d_int, d_int, L_int]},
                    attach="pod_front",
                    pre=T(x_spon, -0.5 * d_spon + sink_int, z_spon + 0.5 * h_spon) @ R(90, 0, 0),
                    details=idet, mirror_ops=["x"], world=np.eye(4)))

    # Linear row of armoured skirt plates along outer side_pod flanks (low-poly for fast checks)
    ns = p["n_skirts"]
    gap_sk = max(0.020 * d_spon, 2.2 * f)
    L_sk = snap((0.92 * d_spon - (ns - 1) * gap_sk) / ns, 0.004)
    pitch_sk = snap(L_sk + gap_sk, 0.004)
    y_sk0 = snap(-0.5 * (ns - 1) * pitch_sk, 0.004)
    t_sk = snap(max(0.28 * w_spon, 2.5 * f), 0.003)
    z_sk_bot = snap(max(0.32 * z_hull, 2.2 * f), 0.003)
    z_sk_bot = snap(apart(z_sk_bot, z_planes, gap_z), 0.003)
    if z_sk_bot > z_spon + 0.25 * h_spon:
        z_sk_bot = snap(max(0.25 * z_hull, 2.0 * f), 0.003)
    z_sk_top = snap(apart(z_spon + 0.65 * h_spon, z_planes + [z_sk_bot], gap_z), 0.003)
    h_sk = snap(max(z_sk_top - z_sk_bot, 4.0 * f), 0.003)
    x_sk = snap(x_spon + 0.5 * w_spon + 0.20 * t_sk, 0.004)
    bp.add(PartSpec("skirt_plates", "armor", "side_pods", "accent",
                    {"type": "box", "size": [t_sk, L_sk, h_sk]},
                    attach="pod_outer", pre=T(x_sk, y_sk0, z_sk_bot),
                    arrays=[{"mode": "linear", "count": ns, "offset": [0.0, pitch_sk, 0.0]}],
                    mirror_ops=["x"], world=np.eye(4)))
    z_planes.extend([z_sk_bot, z_sk_bot + h_sk])

    # 5. Turret ring + collar torus + rotating turret shell
    y_tur = snap(-0.08 * d_hull, 0.01)
    yaw = p["yaw"]
    rot_yaw = R(0, 0, yaw)
    d_tur = snap(min(w_hull * p["tur_w_r"], 0.86 * w_hull), 0.01)
    h_tur = snap(h_hull * p["tur_h_r"], 0.01)
    d_house = snap(min(d_hull * p["tur_d_r"], 0.46 * d_hull), 0.01)

    d_ring = snap(min(0.84 * d_tur, 0.82 * d_house), 0.01)
    h_ring = snap(max(0.24 * h_tur, 3.5 * f), 0.004)
    bp.add(PartSpec("turret_ring", "turret_ring", "hull", "dark",
                    {"type": "cyl", "segments": lv["seg"], "size": [d_ring, d_ring, h_ring]},
                    attach="top_face", world=T(0, y_tur, z_hull_top) @ rot_yaw))

    z_tur = z_hull_top + h_ring
    tur_world = T(0, y_tur, z_tur) @ rot_yaw
    if p["turret_style"] == "hex":
        t_prim = {"type": "cyl", "segments": 6 if lv["seg"] < 12 else 8, "size": [d_tur, d_house, h_tur]}
        tdet = [("taper", {"axis": "z", "factor": 0.78})]
        if lv["bevel"]:
            tdet += bevel_op("top_ring", max(f, 0.16 * h_tur), h_tur, f, min(lv["bevel"], 2))
    elif p["turret_style"] == "rounded":
        t_prim = {"type": "cyl", "segments": lv["seg"], "size": [d_tur, d_house, h_tur]}
        tdet = [("taper", {"axis": "z", "factor": 0.74})]
        if lv["bevel"]:
            tdet += bevel_op("top_ring", max(f, 0.22 * h_tur), h_tur, f, min(lv["bevel"], 2))
    else:
        t_prim = {"type": "box", "size": [d_tur, d_house, h_tur]}
        tdet = [("taper", {"axis": "z", "factor": 0.78})]
        if lv["bevel"]:
            tdet += bevel_op("top_ring", max(f, 0.16 * min(d_tur, h_tur)), min(d_tur, h_tur), f, min(lv["bevel"], 2))
    bp.add(PartSpec("turret", "turret", "turret_ring", "turret", t_prim,
                    attach="top_face", details=tdet, world=tur_world))

    # 6. Rear engine deck vents (strictly behind turret + bustle swing radius)
    r_bustle = snap(0.5 * d_house + 0.28 * d_house, 0.01)
    y_tur_back = y_tur + float(np.hypot(0.5 * d_tur, r_bustle))
    y_v0 = max(y_tur_back + max(0.03 * d_hull, 2.5 * f), 0.24 * d_hull)
    y_v1 = 0.45 * d_hull
    if y_v1 <= y_v0 + 0.06 * d_hull:
        y_v0 = 0.28 * d_hull
        y_v1 = 0.46 * d_hull
    nv = p["n_vents"]
    pitch_v = (y_v1 - y_v0) / max(nv - 1, 1)
    d_v = snap(min(0.46 * pitch_v, max(0.025 * d_hull, 2.2 * f)), 0.003)
    w_v = snap(0.58 * w_hull, 0.01)
    h_v = snap(min(0.65 * h_ring, max(0.16 * h_hull, 2.5 * f)), 0.003)
    bp.add(PartSpec("vents", "vent", "hull", "dark",
                    {"type": "box", "size": [w_v, d_v, h_v]},
                    attach="rear_deck", pre=T(0.0, y_v0, z_hull_top - 0.15 * h_v),
                    arrays=[{"mode": "linear", "count": nv, "offset": [0.0, round(pitch_v, 4), 0.0]}],
                    world=np.eye(4)))

    # 7. Turret mantlet, elevated main barrel, shroud, muzzle brake, and coaxial gun
    y_man = -0.44 * d_house
    z_man = 0.46 * h_tur
    w_man = snap(0.42 * d_tur, 0.005)
    d_man = snap(max(0.52 * h_tur, 4.0 * f), 0.005)
    bp.add(PartSpec("mantlet", "mantlet", "turret", "pod",
                    {"type": "cyl", "segments": max(8, lv["seg"] // 2), "size": [d_man, d_man, w_man]},
                    attach="turret_front",
                    local=T(-0.5 * w_man, y_man, z_man) @ R(0, 90, 0)))

    axis_world = tur_world @ T(0, y_man, z_man) @ R(-elev, 0, 0)
    d_b = snap(max(min(0.32 * h_tur, 0.16 * w_hull), 3.0 * f), 0.004)
    sink_b = max(0.14 * d_house, 2.5 * f)
    b_cuts = min(lv["b_cuts"], max(0, int(L_b / (3.0 * f)) - 1))
    b_det = cuts("z", b_cuts)
    bp.add(PartSpec("main_barrel", "barrel", "turret", "dark",
                    {"type": "cyl", "segments": lv["seg"], "size": [d_b, d_b, L_b]},
                    attach="mantlet_pivot", details=b_det,
                    world=axis_world @ T(0, sink_b, 0) @ R(90, 0, 0)))

    L_sh = snap(0.32 * L_b, 0.005)
    d_sh = snap(1.36 * d_b, 0.004)
    bp.add(PartSpec("barrel_shroud", "shroud", "main_barrel", "pod",
                    {"type": "cyl", "segments": max(8, lv["seg"] // 2), "size": [d_sh, d_sh, L_sh]},
                    attach="barrel_root",
                    world=axis_world @ T(0, sink_b - max(0.03 * L_b, 1.5 * gap_z), 0) @ R(90, 0, 0)))

    d_muz = snap(1.52 * d_b, 0.004)
    L_muz = snap(max(0.13 * L_b, 3.5 * f), 0.004)
    mdet = []
    if lv["recess"]:
        ins_m = fit(max(f, 0.22 * d_muz), d_muz, f)
        if ins_m and 0.5 * d_muz - ins_m >= 2.0 * f:
            mdet.append(("extrude", {"faces": "top", "distance": -round(0.36 * L_muz, 4), "inset": ins_m}))
    bp.add(PartSpec("muzzle_brake", "muzzle", "main_barrel", "accent",
                    {"type": "cyl", "segments": lv["seg"], "size": [d_muz, d_muz, L_muz]},
                    attach="barrel_tip", details=mdet,
                    world=axis_world @ T(0, sink_b - L_b + 0.35 * L_muz, 0) @ R(90, 0, 0)))

    if p["coaxial"]:
        d_cx = snap(max(0.45 * d_b, 2.5 * f), 0.003)
        L_cx = snap(0.38 * L_b, 0.005)
        x_cx = snap(0.5 * w_man + 0.75 * d_cx, 0.004)
        bp.add(PartSpec("coaxial_gun", "barrel", "turret", "dark",
                        {"type": "cyl", "segments": 8, "size": [d_cx, d_cx, L_cx]},
                        attach="turret_coax",
                        world=axis_world @ T(x_cx, sink_b, 0) @ R(90, 0, 0)))

    # 8. Turret cupola dome, rear bustle pod, and optical sensor mast (1-shell details for medium budget)
    cs_, cr_ = lv["cup"]
    d_cup = snap(min(0.36 * d_tur, 0.32 * d_house), 0.005)
    h_cup = snap(max(0.28 * h_tur, 3.5 * f), 0.004)
    cc_s, cc_r = ball_res(min(d_cup, h_cup), cs_, cr_, f)
    bp.add(PartSpec("cupola", "hatch", "turret", "pod",
                    {"type": "uvsphere", "segments": cc_s, "rings": cc_r, "size": [d_cup, d_cup, h_cup]},
                    attach="top_face_sunk", local=T(0.16 * d_tur, 0.10 * d_house, h_tur - 0.18 * h_cup)))
    h_cr = snap(max(0.28 * h_cup, 3.0 * f), 0.004)
    d_cr = snap(0.92 * d_cup + 0.5 * h_cr, 0.004)
    bp.add(PartSpec("cupola_ring", "flange", "cupola", "dark",
                    {"type": "torus", "segments": lv["seg"], "minor_segments": lv["rim_min"],
                     "thickness": torus_thickness(0.84), "size": [d_cr, d_cr, h_cr]},
                    attach="cupola_rim", local=T(0, 0, 0.10 * h_cup)))

    w_bus = snap(0.72 * d_tur, 0.005)
    d_bus = snap(0.32 * d_house, 0.005)
    h_bus = snap(0.68 * h_tur, 0.005)
    cb_s, cb_r = ball_res(min(w_bus, d_bus, h_bus), cs_, cr_, f)
    bp.add(PartSpec("bustle", "bustle", "turret", "accent",
                    {"type": "uvsphere", "segments": cb_s, "rings": cb_r, "size": [w_bus, d_bus, h_bus]},
                    attach="rear_sunk", local=T(0, 0.40 * d_house, 0.14 * h_tur)))

    if p["sensor"]:
        ws_m = snap(max(0.08 * d_tur, 2.5 * f), 0.003)
        hs_m = snap(max(0.26 * h_tur, 3.0 * f), 0.003)
        xs_m = snap(-0.18 * d_tur, 0.003)
        ys_m = snap(-0.08 * d_house, 0.003)
        bp.add(PartSpec("sensor_mast", "mount", "turret", "pod",
                        {"type": "box", "size": [ws_m, ws_m, hs_m]},
                        attach="top_face_sunk", local=T(xs_m, ys_m, h_tur - 0.16 * hs_m)))

        ws_h = snap(max(1.8 * ws_m, 0.18 * d_tur, 3.5 * f), 0.003)
        ds_h = snap(max(1.15 * ws_h, 3.5 * f), 0.003)
        hs_h = snap(max(0.85 * ws_h, 3.5 * f), 0.003)
        sh_s, sh_r = ball_res(min(ws_h, ds_h, hs_h), cs_, max(4, cr_ - 2), f)
        bp.add(PartSpec("sensor_head", "sensor", "sensor_mast", "turret",
                        {"type": "uvsphere", "segments": sh_s, "rings": sh_r, "size": [ws_h, ds_h, hs_h]},
                        attach="top_face_sunk",
                        local=T(0, 0, hs_m - 0.14 * hs_h)))

        dl = snap(min(0.55 * min(ws_h, hs_h), max(0.06 * d_tur, 2.5 * f)), 0.003)
        ll = snap(max(0.06 * d_tur, 2.5 * f), 0.003)
        bp.add(PartSpec("sensor_lens", "lens", "sensor_head", "lens",
                        {"type": "cyl", "segments": 8, "size": [dl, dl, ll]},
                        attach="front_sunk",
                        local=T(0, -0.5 * ds_h + 0.35 * ll, 0.5 * hs_h) @ R(90, 0, 0)))

    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
