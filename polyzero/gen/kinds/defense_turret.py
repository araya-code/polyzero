"""defense_turret (scifi_vehicles): round stepped base with radial ribs, rotating collar ring, trunnion yoke,
gun housing elevated 0-45 deg, 1-4 barrels in a linear row or radial gatling cluster with muzzle brakes and clamps,
optional angled cheek shields, side cooling vents, and a targeting sensor pod. 1-5 m.

Tree: base -> base_ribs; base -> ring -> yoke; ring -> gun_housing -> (vents, shields, sensor_arm ->
      sensor_head -> sensor_lens, barrels -> (muzzle_brakes, barrel_clamps)).
"""
import numpy as np

from ..grammar import (Blueprint, PartSpec, R, T, apothem, chance, draw, draw_int, feature_floor, fit_budget,
                       snap, snap_angle)
from ..parts_scifi_b import apart, ball_res, bevel_op, cuts, distinct, ensure_palette, fit, palette, torus_thickness, unique_colour

KIND = "defense_turret"
FAMILY = "scifi_vehicles"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "axisym", "hierarchy")

BASE = {
    "base": "#475569",
    "ring": "#334155",
    "housing": "#64748B",
    "barrel": "#1E293B",
    "accent": "#D97706",
    "lens": "#38BDF8",
}
HOUSING_TONES = ("#64748B", "#78716C", "#52606D", "#4B5563", "#8D99AE", "#3F4E4F")
ACCENT_TONES = ("#D97706", "#E11D48", "#0EA5E9", "#10B981", "#EAB308")

LEVELS = [
    {"base_seg": 10, "ring_seg": 10, "bar_seg": 8, "cup": (8, 4), "rim_min": 3, "ribs": 4, "vents": 2, "clamps": 1, "b_cuts": 0, "base_cuts": 0, "h_cuts": 0, "bevel": 0, "recess": False},
    {"base_seg": 12, "ring_seg": 12, "bar_seg": 8, "cup": (8, 4), "rim_min": 4, "ribs": 4, "vents": 2, "clamps": 1, "b_cuts": 1, "base_cuts": 0, "h_cuts": 1, "bevel": 1, "recess": True},
    {"base_seg": 12, "ring_seg": 12, "bar_seg": 8, "cup": (12, 6), "rim_min": 4, "ribs": 4, "vents": 2, "clamps": 1, "b_cuts": 1, "base_cuts": 0, "h_cuts": 2, "bevel": 1, "recess": True},
    {"base_seg": 16, "ring_seg": 16, "bar_seg": 8, "cup": (12, 6), "rim_min": 4, "ribs": 4, "vents": 2, "clamps": 1, "b_cuts": 1, "base_cuts": 1, "h_cuts": 3, "bevel": 2, "recess": True},
    {"base_seg": 16, "ring_seg": 16, "bar_seg": 8, "cup": (16, 12), "rim_min": 6, "ribs": 4, "vents": 2, "clamps": 1, "b_cuts": 0, "base_cuts": 0, "h_cuts": 2, "bevel": 2, "recess": True},
    {"base_seg": 16, "ring_seg": 16, "bar_seg": 10, "cup": (16, 16), "rim_min": 6, "ribs": 4, "vents": 2, "clamps": 1, "b_cuts": 0, "base_cuts": 1, "h_cuts": 4, "bevel": 2, "recess": True},
    {"base_seg": 16, "ring_seg": 16, "bar_seg": 12, "cup": (16, 16), "rim_min": 8, "ribs": 6, "vents": 2, "clamps": 1, "b_cuts": 2, "base_cuts": 2, "h_cuts": 6, "bevel": 2, "recess": True},
    {"base_seg": 16, "ring_seg": 16, "bar_seg": 12, "cup": (16, 16), "rim_min": 8, "ribs": 8, "vents": 2, "clamps": 2, "b_cuts": 3, "base_cuts": 4, "h_cuts": 10, "bevel": 2, "recess": True},
]
START = {"small": 0, "medium": 4}


def _params(rng, budget, preset):
    p = {}
    p["D_base"] = snap(draw(rng, preset, 1.4, 0.85, 2.2), 0.02)
    p["h_base"] = snap(p["D_base"] * draw(rng, preset, 0.24, 0.16, 0.34), 0.01)
    p["ring_ratio"] = draw(rng, preset, 0.68, 0.56, 0.78)
    p["h_ring"] = snap(p["D_base"] * draw(rng, preset, 0.14, 0.10, 0.22), 0.01)

    if preset == "plain":
        p["elev"] = 15.0
    elif preset == "varied":
        p["elev"] = snap_angle(float(rng.uniform(0.0, 45.0)))
    else:
        p["elev"] = snap_angle(float(rng.uniform(15.0, 45.0)))

    p["yaw"] = 0.0 if preset == "plain" else snap_angle(float(rng.uniform(-30.0, 30.0)))
    p["barrel_mode"] = "row" if (preset == "plain" or chance(rng, 0.65)) else "gatling"
    if p["barrel_mode"] == "row":
        p["n_barrels"] = 2 if preset == "plain" else int(rng.integers(1, 5))
    else:
        p["n_barrels"] = int(rng.choice([3, 4]))

    p["w_house_r"] = draw(rng, preset, 0.54, 0.44, 0.64)
    p["h_house_r"] = draw(rng, preset, 0.44, 0.34, 0.56)
    p["d_house_r"] = draw(rng, preset, 0.90, 0.72, 1.15)
    p["house_style"] = "box" if preset == "plain" else str(rng.choice(["box", "taper", "rounded"]))
    p["barrel_len_r"] = draw(rng, preset, 1.15, 0.75, 1.65)
    p["shields"] = True if preset == "plain" else chance(rng, 0.65)
    p["sensor"] = True if preset != "hard" else chance(rng, 0.85)
    p["clamps_on"] = (preset == "plain") or (budget == "medium") or chance(rng, 0.65)
    p["vents_on"] = (preset == "plain") or (budget == "medium") or chance(rng, 0.75)

    c = palette(rng, BASE, preset, 0.1)
    if preset != "plain":
        c["housing"] = palette(rng, {"h": str(rng.choice(HOUSING_TONES))}, preset, 0.06)["h"]
        c["accent"] = palette(rng, {"a": str(rng.choice(ACCENT_TONES))}, preset, 0.06)["a"]
    used = ["base", "ring", "housing", "barrel", "accent"] + (["lens"] if p["sensor"] else [])
    if preset == "hard" and p["sensor"]:
        c["base"] = c["ring"]
    ensure_palette(c, used, (("ring", "base"), ("barrel", "ring"), ("accent", "housing")))
    if preset == "hard" and p["sensor"]:
        unique_colour(c, "lens", used, BASE["lens"])
    elif not p["sensor"]:
        c["lens"] = c["accent"]
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    Db = p["D_base"]
    hb = p["h_base"]
    Dr = snap(Db * p["ring_ratio"], 0.01)
    hr = p["h_ring"]
    elev = p["elev"]

    w_house = snap(Dr * p["w_house_r"], 0.01)
    h_house = snap(Dr * p["h_house_r"], 0.01)
    d_house = snap(Dr * p["d_house_r"], 0.01)
    L_b = snap(min(Db * p["barrel_len_r"], 4.5 - 0.5 * d_house), 0.01)

    diag = float(np.linalg.norm([max(Db, d_house + L_b), Db, hb + hr + h_house + L_b * np.sin(np.radians(elev))]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])

    # 1. Round base with radial ribs
    bdet = [("taper", {"axis": "z", "factor": 0.88})]
    bw_b = fit(max(f, 0.14 * hb), hb, f) if lv["bevel"] else None
    if bw_b:
        bdet += [("bevel", {"edges": "top_ring", "width": bw_b, "segments": min(lv["bevel"], 2)})]
    bc = min(lv["base_cuts"], max(0, int((hb - (bw_b or 0.0)) / (2.8 * f)) - 1))
    bdet += cuts("z", bc, lo=0.08, hi=0.80 if bw_b else 0.92)
    bp.add(PartSpec("base", "base", None, "base",
                    {"type": "cyl", "segments": lv["base_seg"], "size": [Db, Db, hb]},
                    attach="ground", details=bdet, world=np.eye(4)))

    n_ribs = lv["ribs"] if lv["base_seg"] >= 16 else min(lv["ribs"], 6 if lv["base_seg"] == 12 else 4)
    if lv["base_seg"] == 12 and n_ribs == 8:
        n_ribs = 6
    ap_b = apothem(0.5 * Db, lv["base_seg"])
    w_rib = snap(max(0.06 * Db, 2.5 * f), 0.002)
    t_rib = snap(max(0.08 * Db, 3.0 * f), 0.002)
    h_rib = snap(max(0.58 * hb, 3.0 * f), 0.002)
    h_rib = min(h_rib, snap(hb - 2.2 * max(0.006, 1.5 * f), 0.002))
    z_rib = snap(0.5 * (hb - h_rib), 0.002)
    r_rib = 0.88 * ap_b + 0.25 * t_rib
    bp.add(PartSpec("base_ribs", "rib", "base", "accent",
                    {"type": "box", "size": [t_rib, w_rib, h_rib]},
                    attach="base_side", pre=T(r_rib, 0, z_rib),
                    arrays=[{"mode": "radial", "count": n_ribs, "axis": "z", "angle": 360}],
                    world=np.eye(4)))

    # 2. Rotating ring stacked on base
    z_ring = hb
    rdet = []
    bw_r = fit(max(f, 0.16 * hr), hr, f) if lv["bevel"] else None
    if bw_r:
        rdet += [("bevel", {"edges": "top_ring", "width": bw_r, "segments": min(lv["bevel"], 2)})]
    rc = min(lv["base_cuts"] // 2, max(0, int((hr - (bw_r or 0.0)) / (2.8 * f)) - 1))
    rdet += cuts("z", rc, lo=0.08, hi=0.78 if bw_r else 0.92)
    bp.add(PartSpec("ring", "turret_ring", "base", "ring",
                    {"type": "cyl", "segments": lv["ring_seg"], "size": [Dr, Dr, hr]},
                    attach="top_face", details=rdet, world=T(0, 0, z_ring) @ R(0, 0, p["yaw"])))
    h_rcol = snap(max(0.28 * hr, 3.0 * f), 0.004)
    d_rcol = snap(min(Dr + 0.5 * h_rcol, 1.05 * Dr), 0.004)
    bp.add(PartSpec("ring_collar", "flange", "ring", "accent",
                    {"type": "torus", "segments": lv["ring_seg"], "minor_segments": lv["rim_min"],
                     "thickness": torus_thickness(0.84), "size": [d_rcol, d_rcol, h_rcol]},
                    attach="collar_ring", world=T(0, 0, z_ring + 0.35 * hr) @ R(0, 0, p["yaw"])))

    rot_yaw = R(0, 0, p["yaw"])
    z_ring_top = z_ring + hr

    # 3. Trunnion yoke cheeks on ring top
    er = np.radians(elev)
    z_piv = snap(z_ring_top + 0.72 * d_house * np.sin(er) + 0.5 * h_house * np.cos(er) + max(0.05 * Db, 2.5 * f), 0.01)
    ap_r = apothem(0.5 * Dr, lv["ring_seg"])
    w_cheek = snap(max(0.14 * w_house, 3.0 * f), 0.002)
    x_cheek = snap(0.5 * w_house + 0.30 * w_cheek, 0.002)
    max_d_cheek = 2.0 * np.sqrt(max(0.001, (ap_r - max(0.01 * Db, f)) ** 2 - (x_cheek + 0.5 * w_cheek) ** 2))
    d_cheek = snap(min(0.36 * d_house, max(0.08 * Db, 0.9 * max_d_cheek)), 0.002)
    h_yoke = snap(z_piv + 0.22 * h_house - z_ring_top, 0.002)
    ydet = bevel_op("top_ring", max(f, 0.15 * w_cheek), min(w_cheek, d_cheek), f, 1) if lv["bevel"] else []
    bp.add(PartSpec("yoke", "yoke", "ring", "ring",
                    {"type": "box", "size": [w_cheek, d_cheek, h_yoke]},
                    attach="top_face", pre=T(x_cheek, 0, z_ring_top), details=ydet,
                    mirror_ops=["x"], world=rot_yaw))

    # 4. Gun housing pivoted at (0, 0, z_piv) elevated by -elev around X
    gun_world = rot_yaw @ T(0, 0, z_piv) @ R(-elev, 0, 0) @ T(0, 0, -0.5 * h_house)
    axis_world = rot_yaw @ T(0, 0, z_piv) @ R(-elev, 0, 0)
    hdet = []
    if p["house_style"] == "taper":
        hdet.append(("taper", {"axis": "z", "factor": 0.76}))
    elif p["house_style"] == "rounded" and lv["bevel"]:
        bw_h = fit(max(f, 0.26 * min(w_house, h_house)), min(w_house, h_house), f)
        if bw_h:
            hdet.append(("bevel", {"edges": "top_ring", "width": bw_h, "segments": min(lv["bevel"], 2)}))
    elif lv["bevel"]:
        bw_h = fit(max(f, 0.10 * min(w_house, h_house)), min(w_house, h_house), f)
        if bw_h:
            hdet.append(("bevel", {"edges": "top_ring", "width": bw_h, "segments": min(lv["bevel"], 2)}))
    hc = min(lv["h_cuts"], max(0, int(d_house / (2.8 * f)) - 1))
    hdet += cuts("y", hc, lo=0.14, hi=0.86)
    bp.add(PartSpec("gun_housing", "housing", "yoke", "housing",
                    {"type": "box", "size": [w_house, d_house, h_house]},
                    attach="yoke_trunnion", details=hdet, world=gun_world))

    # Effective half-width of gun_housing at mid-height (accounts for taper / top bevel)
    x_house_wall = 0.5 * w_house * (0.86 if p["house_style"] == "taper" else 0.92 if p["house_style"] == "rounded" else 1.0)

    # 5. Side cooling vents on rear half of gun_housing (strictly behind yoke)
    if p["vents_on"]:
        nv = lv["vents"]
        y_v0 = max(0.24 * d_house, 0.5 * d_cheek + 0.25 * h_house * np.sin(er) + 0.04 * d_house)
        y_v1 = 0.46 * d_house
        if y_v1 <= y_v0 + 0.05 * d_house:
            y_v0 = 0.24 * d_house
            y_v1 = 0.46 * d_house
        span_v = y_v1 - y_v0
        pitch_v = span_v / max(nv - 1, 1)
        t_v = snap(min(0.45 * pitch_v, max(0.025 * Db, 2.2 * f)), 0.002)
        d_v = snap(max(0.075 * w_house, 2.5 * f), 0.002)
        h_v = snap(0.46 * h_house, 0.002)
        v_arr = [{"mode": "linear", "count": nv, "offset": [0.0, round(pitch_v, 4), 0.0]}] if nv > 1 else []
        x_v = x_house_wall + 0.18 * d_v
        if p["house_style"] == "taper":
            x_v = 0.44 * w_house
        bp.add(PartSpec("vents", "vent", "gun_housing", "barrel",
                        {"type": "box", "size": [d_v, t_v, h_v]},
                        attach="side_sunk", pre=T(x_v, y_v0, 0.26 * h_house),
                        arrays=v_arr, mirror_ops=["x"], world=gun_world))

    # 6. Optional angled cheek shields on front sides of gun_housing (clear of yoke)
    if p["shields"]:
        t_sh = snap(max(0.055 * Db, 2.5 * f), 0.002)
        d_sh = snap(0.32 * d_house, 0.002)
        h_sh = snap(0.72 * h_house, 0.002)
        x_sh = x_house_wall + 0.18 * t_sh
        if p["house_style"] == "taper":
            x_sh = 0.44 * w_house + 0.18 * t_sh
        bp.add(PartSpec("shields", "shield", "gun_housing", "accent",
                        {"type": "box", "size": [t_sh, d_sh, h_sh]},
                        attach="front_cheek",
                        pre=T(x_sh, -0.44 * d_house, 0.14 * h_house) @ R(0, 0, 15.0),
                        details=bevel_op("top_ring", max(f, 0.15 * t_sh), t_sh, f, 1) if lv["bevel"] else [],
                        mirror_ops=["x"], world=gun_world))

    # 7. Barrels in linear row or radial gatling cluster
    nb = p["n_barrels"]
    sink_b = max(0.10 * d_house, 2.0 * f)
    y_b_start = -0.5 * d_house + sink_b
    b_cuts = lv["b_cuts"]
    while b_cuts > 0 and L_b / (b_cuts + 1) < 2.5 * f:
        b_cuts -= 1

    if p["barrel_mode"] == "row":
        d_b = snap(min(0.32 * h_house, (0.72 * w_house) / max(1.45 * nb - 0.45, 1.0)), 0.002)
        d_b = max(d_b, snap(3.0 * f, 0.002))
        pitch_b = snap(1.42 * d_b, 0.002)
        x0_b = -0.5 * (nb - 1) * pitch_b
        b_arr = [{"mode": "linear", "count": nb, "offset": [pitch_b, 0.0, 0.0]}] if nb > 1 else []
        b_pre = T(x0_b, y_b_start, 0.0) @ R(90, 0, 0)
        r_gat = 0.0
    else:
        r_gat = snap(min(0.22 * w_house, 0.22 * h_house), 0.002)
        d_b = snap(min(0.76 * 2.0 * r_gat * np.sin(np.pi / nb), 0.24 * h_house), 0.002)
        d_b = max(d_b, snap(3.0 * f, 0.002))
        b_arr = [{"mode": "radial", "count": nb, "axis": "y", "angle": 360}]
        b_pre = T(r_gat, y_b_start, 0.0) @ R(90, 0, 0)

    b_prim = {"type": "cyl", "segments": lv["bar_seg"], "size": [d_b, d_b, L_b]}
    if b_arr:
        bp.add(PartSpec("barrels", "barrel", "gun_housing", "barrel", b_prim, attach="housing_front",
                        pre=b_pre, details=cuts("y", b_cuts), arrays=b_arr, world=axis_world))
    else:
        bp.add(PartSpec("barrels", "barrel", "gun_housing", "barrel", b_prim, attach="housing_front",
                        details=cuts("z", b_cuts), world=axis_world @ b_pre))

    # 8. Muzzle brakes at barrel tips (with recessed bore)
    y_tip = y_b_start - L_b
    d_muz = snap(min(1.32 * d_b, 0.92 * (pitch_b if p["barrel_mode"] == "row" and nb > 1 else 2.0 * r_gat * np.sin(np.pi / nb) if p["barrel_mode"] == "gatling" else 2.0 * d_b)), 0.002)
    d_muz = max(d_muz, snap(d_b + max(0.008, 1.5 * f), 0.002))
    L_muz = snap(max(0.14 * L_b, 3.0 * f), 0.002)
    y_muz = y_tip + 0.3 * L_muz
    muz_pre = T(x0_b if p["barrel_mode"] == "row" else r_gat, y_muz, 0.0) @ R(90, 0, 0)
    ins = fit(max(f, 0.18 * d_muz), d_muz, f) if lv["recess"] else None
    if b_arr:
        muz_det = [("extrude", {"faces": "side_-y", "distance": -round(0.35 * L_muz, 4), "inset": ins})] if ins else []
        bp.add(PartSpec("muzzle_brakes", "muzzle", "barrels", "accent",
                        {"type": "cyl", "segments": lv["bar_seg"], "size": [d_muz, d_muz, L_muz]},
                        attach="barrel_tip", pre=muz_pre, details=muz_det, arrays=b_arr, world=axis_world))
    else:
        muz_det = [("extrude", {"faces": "top", "distance": -round(0.35 * L_muz, 4), "inset": ins})] if ins else []
        bp.add(PartSpec("muzzle_brakes", "muzzle", "barrels", "accent",
                        {"type": "cyl", "segments": lv["bar_seg"], "size": [d_muz, d_muz, L_muz]},
                        attach="barrel_tip", details=muz_det, world=axis_world @ muz_pre))

    # 9. Barrel clamps along barrels
    w_man = snap(0.84 * w_house, 0.002)
    if p["clamps_on"]:
        nc = lv["clamps"]
        yc0 = -0.5 * d_house - 0.16 * L_b
        yc1 = y_tip + 0.24 * L_b
        L_cl = snap(max(0.055 * L_b, 2.5 * f), 0.002)
        pitch_c = (yc0 - yc1) / max(nc - 1, 1)
        c_arr = [{"mode": "linear", "count": nc, "offset": [0.0, round(-pitch_c, 4), 0.0]}] if nc > 1 else []
        if p["barrel_mode"] == "row":
            wc = snap((nb - 1) * pitch_b + d_b + max(0.03 * Db, 2.5 * f), 0.002)
            gap_x = max(0.024, 3.0 * f)
            if abs(wc - w_man) < gap_x:
                wc = snap(w_man + gap_x, 0.002)
            hc = snap(d_b + max(0.03 * Db, 2.5 * f), 0.002)
            c_prim = {"type": "box", "size": [wc, L_cl, hc]}
            c_pre = T(0, yc0, -0.5 * hc)
        else:
            dc = snap(2.0 * r_gat + d_b + max(0.03 * Db, 2.5 * f), 0.002)
            c_prim = {"type": "cyl", "segments": lv["bar_seg"], "size": [dc, dc, L_cl]}
            c_pre = T(0, yc0, 0) @ R(90, 0, 0)
        cdet = bevel_op("all", max(f, 0.14 * L_cl), L_cl, f, 1) if lv["bevel"] and p["barrel_mode"] == "row" else []
        if nc > 1:
            bp.add(PartSpec("barrel_clamps", "clamp", "barrels", "housing", c_prim, attach="around_barrels",
                            pre=c_pre, details=cdet, arrays=c_arr, world=axis_world))
        else:
            bp.add(PartSpec("barrel_clamps", "clamp", "barrels", "housing", c_prim, attach="around_barrels",
                            details=cdet, world=axis_world @ c_pre))

    # 10. Optional targeting sensor pod on top of gun_housing
    cs_, cr_ = lv["cup"]
    if p["sensor"]:
        ws_a = snap(max(0.06 * Db, 2.5 * f), 0.002)
        hs_a = snap(max(0.18 * h_house, 2.5 * f), 0.002)
        xs = snap(-0.22 * w_house, 0.002)
        ys = snap(-0.10 * d_house, 0.002)
        sink_s = min(0.2 * hs_a, 0.15 * h_house)
        bp.add(PartSpec("sensor_arm", "mount", "gun_housing", "ring",
                        {"type": "box", "size": [ws_a, ws_a, hs_a]},
                        attach="top_face_sunk", local=T(xs, ys, h_house - sink_s)))

        ws_h = snap(max(1.8 * ws_a, 0.16 * Dr, 3.5 * f), 0.002)
        ds_h = snap(max(1.15 * ws_h, 4.0 * f), 0.002)
        hs_h = snap(max(0.85 * ws_h, 3.5 * f), 0.002)
        ss_, sr_ = ball_res(min(ws_h, ds_h, hs_h), cs_, max(4, cr_ - 2), f)
        bp.add(PartSpec("sensor_head", "sensor", "sensor_arm", "housing",
                        {"type": "uvsphere", "segments": ss_, "rings": sr_, "size": [ws_h, ds_h, hs_h]},
                        attach="top_face_sunk", local=T(0, 0, hs_a - 0.14 * hs_h)))

        dl = snap(min(0.55 * min(ws_h, hs_h), max(0.04 * Db, 2.5 * f)), 0.002)
        ll = snap(max(0.045 * Db, 2.5 * f), 0.002)
        ldet = []
        ins_l = fit(max(f, 0.20 * dl), dl, f)
        if ins_l:
            ldet.append(("inset", {"faces": "top", "width": ins_l}))
        bp.add(PartSpec("sensor_lens", "lens", "sensor_head", "lens",
                        {"type": "cyl", "segments": 8, "size": [dl, dl, ll]},
                        attach="front_sunk", details=ldet,
                        local=T(0, -0.5 * ds_h + 0.35 * ll, 0.5 * hs_h) @ R(90, 0, 0)))

    # 11. Top commander cupola dome + mantlet drum + rear bustle on gun_housing (1-shell details)
    d_cup = snap(min(0.34 * w_house, 0.30 * d_house), 0.002)
    h_cup = snap(max(0.24 * h_house, 3.0 * f), 0.002)
    cs_c, cr_c = ball_res(min(d_cup, h_cup), cs_, cr_, f)
    bp.add(PartSpec("cupola", "hatch", "gun_housing", "ring",
                    {"type": "uvsphere", "segments": cs_c, "rings": cr_c, "size": [d_cup, d_cup, h_cup]},
                    attach="top_face_sunk",
                    local=T(0.14 * w_house, 0.14 * d_house, h_house - 0.15 * h_cup)))
    h_ccol = snap(max(0.28 * h_cup, 3.0 * f), 0.004)
    d_ccol = snap(min(0.92 * d_cup + 0.45 * h_ccol, 1.02 * d_cup), 0.004)
    bp.add(PartSpec("cupola_ring", "flange", "cupola", "accent",
                    {"type": "torus", "segments": lv["ring_seg"], "minor_segments": lv["rim_min"],
                     "thickness": torus_thickness(0.84), "size": [d_ccol, d_ccol, h_ccol]},
                    attach="cupola_rim", local=T(0, 0, 0.10 * h_cup)))

    # Cylindrical trunnion mantlet protruding slightly from front of gun_housing around barrel roots
    d_man = snap(0.76 * h_house, 0.002)
    bp.add(PartSpec("mantlet", "mantlet", "gun_housing", "ring",
                    {"type": "cyl", "segments": max(8, cs_c), "size": [d_man, d_man, w_man]},
                    attach="housing_front",
                    local=T(-0.5 * w_man, -0.5 * d_house, 0.5 * h_house) @ R(0, 90, 0)))

    # Rear counterweight bustle pod on back of gun_housing
    w_bus = snap(0.76 * w_house, 0.002)
    d_bus = snap(0.32 * d_house, 0.002)
    h_bus = snap(0.72 * h_house, 0.002)
    cs_b, cr_b = ball_res(min(w_bus, d_bus, h_bus), cs_, max(4, cr_ - 2), f)
    bp.add(PartSpec("bustle", "bustle", "gun_housing", "accent",
                    {"type": "uvsphere", "segments": cs_b, "rings": cr_b, "size": [w_bus, d_bus, h_bus]},
                    attach="rear_sunk",
                    local=T(0, 0.42 * d_house, 0.14 * h_house)))

    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
