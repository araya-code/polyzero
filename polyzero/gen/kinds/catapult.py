"""catapult (medieval_fantasy): wheeled or skid timber base frame (2-6 m long), A-frame uprights with cross
brace and pivot axle, throwing arm tilted 20-70 deg with recessed bucket/cup (and optional stone projectile),
optional hanging trebuchet counterweight hopper on the front end.

Tree: skids -> {crossbars, axles -> {wheel_rims, wheel_hubs, spokes_f, spokes_r}, uprights_f, uprights_r ->
      {top_brace, x_brace, pivot -> arm -> {arm_bands, cup -> stone, cw_axle -> cw_hangers -> cw_box}}}.
Flush rule: every cross-piece, brace, axle and band has a distinct thickness from its parent beam so no two
boxes share a face plane; wheel spokes stop cleanly inside hub and rim.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, fit_budget, snap
from ..parts_medieval_b import cuts, distinct, fit, linear_array_part, palette, torus_thickness, unique_colour

KIND = "catapult"
FAMILY = "medieval_fantasy"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "thin", "open_frame", "hierarchy")

BASE = {
    "wood": "#7A5234",
    "wood2": "#5C3D26",
    "arm": "#8F6340",
    "metal": "#4A4E59",
    "stone": "#8D9299",
    "accent": "#C99B3B",
}
WOODS = ("#7A5234", "#5C3D26", "#8F6340", "#4A2E1F", "#6B4C35")
METALS = ("#4A4E59", "#3A3F4B", "#6E737D", "#7C623C")

# seg: cyl/wheel/cup segments; sp_n: radial spoke segments; cuts: beam loopcuts; bevel: 0/1/2; pocket: recessed cup
LEVELS = [
    {"seg": 8, "w_seg": 8, "sp_seg": 4, "cuts": 0, "bevel": 0, "pocket": False, "ico": 1},
    {"seg": 8, "w_seg": 10, "sp_seg": 4, "cuts": 1, "bevel": 1, "pocket": True, "ico": 1},
    {"seg": 10, "w_seg": 12, "sp_seg": 6, "cuts": 1, "bevel": 1, "pocket": True, "ico": 1},
    {"seg": 12, "w_seg": 12, "sp_seg": 6, "cuts": 2, "bevel": 1, "pocket": True, "ico": 1},
    {"seg": 12, "w_seg": 16, "sp_seg": 6, "cuts": 2, "bevel": 2, "pocket": True, "ico": 2},
    {"seg": 16, "w_seg": 16, "sp_seg": 8, "cuts": 3, "bevel": 2, "pocket": True, "ico": 2},
    {"seg": 16, "w_seg": 16, "sp_seg": 8, "cuts": 4, "bevel": 2, "pocket": True, "ico": 2},
    {"seg": 16, "w_seg": 16, "sp_seg": 8, "cuts": 6, "bevel": 2, "pocket": True, "ico": 2},
]
START = {"small": 1, "medium": 5}


def _params(rng, budget, preset):
    p = {}
    p["L"] = snap(draw(rng, preset, 3.6, 2.0, 5.8), 0.1)
    p["W_frac"] = draw(rng, preset, 0.44, 0.36, 0.54)
    p["trebuchet"] = False if preset == "plain" else chance(rng, 0.45 if preset == "varied" else 0.50)
    p["wheeled"] = True if preset == "plain" else chance(rng, 0.65)
    p["n_spokes"] = 6 if preset == "plain" else int(rng.choice([6, 8, 10]))
    p["n_cross"] = draw_int(rng, preset, 3, 2, 4)
    p["h_frac"] = draw(rng, preset, 0.58 if p["trebuchet"] else 0.46, 0.40, 0.72)
    p["arm_elev"] = draw(rng, preset, 34.0, 22.0, 62.0)
    p["arm_len_frac"] = draw(rng, preset, 0.92, 0.78, 1.05)
    p["stone"] = True if preset == "plain" else chance(rng, 0.70)
    p["x_brace"] = False if preset == "plain" else chance(rng, 0.65)

    c = palette(rng, BASE, preset, 0.08)
    if preset != "plain":
        c["wood"] = palette(rng, {"w": str(rng.choice(WOODS))}, preset, 0.06)["w"]
        c["wood2"] = c["wood"] if chance(rng, 0.4) else palette(rng, {"w": str(rng.choice(WOODS))}, preset, 0.06)["w"]
        c["arm"] = palette(rng, {"a": str(rng.choice(WOODS))}, preset, 0.06)["a"]
        c["metal"] = palette(rng, {"m": str(rng.choice(METALS))}, preset, 0.06)["m"]
    else:
        c["wood2"] = c["wood"]
        c["arm"] = c["wood"]
    if c["metal"] == c["wood"]:
        c["metal"] = BASE["metal"]
    if c["stone"] in (c["wood"], c["metal"]):
        unique_colour(c, "stone", ["wood", "wood2", "arm", "metal"], BASE["stone"])
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    L = p["L"]
    W = snap(p["W_frac"] * L, 0.05)
    H_up = snap(p["h_frac"] * L, 0.05)
    diag = float(np.linalg.norm([W + 0.4, L + 0.6, H_up + 0.8]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])

    # Beam cross-sections
    bw = snap(max(0.036 * L, 3.0 * f, 0.075), 0.005)
    bh = snap(1.15 * bw, 0.005)
    # Thin brace thickness: < 0.02 * diag when desired, yet >= 2.4 * f
    t_brace = snap(min(0.017 * diag, max(0.48 * bw, 2.4 * f)), 0.002)
    t_brace = max(t_brace, snap(2.4 * f, 0.002))

    # Wheels or Skids ----------------------------------------------------------------------------------------------
    if p["wheeled"]:
        R_w = snap(max(0.095 * L, 0.24), 0.01)
        t_tire = snap(max(0.20 * R_w, 2.8 * f), 0.002)
        w_rim = snap(max(0.65 * bw, 2.6 * f), 0.002)
        z_axle = R_w
        z_skid = z_axle + 0.20 * bw
    else:
        z_skid = 0.0

    # Side skids (root, mirrored in X)
    x_skid = 0.5 * W - 0.5 * bw
    sdet = cuts("y", lv["cuts"], 0.15, 0.85)
    sw = fit(max(1.2 * f, 0.14 * bw), bw, f)
    if lv["bevel"] and sw:
        sdet.append(("bevel", {"edges": "all", "width": sw, "segments": 1}))
    bp.add(PartSpec("skids", "frame", None, "wood",
                    {"type": "box", "size": [bw, L, bh]},
                    attach="ground" if not p["wheeled"] else "on_axles",
                    details=sdet,
                    pre=T(x_skid, 0.0, z_skid),
                    mirror_ops=["x"], world=np.eye(4)))

    # Crossbars between skids (thinner in Z so never flush with skids!)
    h_cb = snap(0.78 * bh, 0.002)
    w_cb = snap(0.75 * bw, 0.002)
    L_cb = round(W - 0.8 * bw, 4)
    y_cb0 = -0.38 * L
    y_cb1 = 0.38 * L
    nc = p["n_cross"]
    cbdet = cuts("x", min(lv["cuts"], 2), 0.2, 0.8)
    cbw = fit(max(f, 0.12 * w_cb), min(w_cb, h_cb), f)
    if lv["bevel"] and cbw:
        cbdet.append(("bevel", {"edges": "all", "width": cbw, "segments": 1}))
    bp.add(linear_array_part(
        "crossbars", "frame", "skids", "wood2",
        {"type": "box", "size": [L_cb, w_cb, h_cb]},
        attach="between_skids",
        pre=T(0.0, y_cb0, z_skid + 0.5 * (bh - h_cb)),
        count=nc, offset=[0.0, (y_cb1 - y_cb0) / max(nc - 1, 1), 0.0],
        details=cbdet,
    ))

    # Wheels & Axles
    if p["wheeled"]:
        d_ax = snap(max(0.65 * bw, 2.6 * f), 0.002)
        x_wheel = 0.5 * W + 0.5 * w_rim + 0.015
        L_ax = round(2.0 * (x_wheel + 0.5 * w_rim + 0.02), 4)
        y_ax_f = -0.32 * L
        y_ax_r = 0.32 * L
        bp.add(linear_array_part(
            "axles", "axle", "skids", "wood2",
            {"type": "cyl", "segments": lv["seg"], "size": [d_ax, d_ax, L_ax]},
            attach="under_skids",
            pre=T(-0.5 * L_ax, y_ax_f, z_axle) @ R(0, 90, 0),
            count=2, offset=[0.0, y_ax_r - y_ax_f, 0.0],
        ))
        thk_w = round(float(np.clip(t_tire / (2.0 * R_w), 0.06, 0.42)), 4)
        rim_prim = {"type": "torus", "segments": lv["w_seg"], "minor_segments": 4,
                    "thickness": thk_w, "size": [2.0 * R_w, 2.0 * R_w, w_rim]}
        for tag_w, y_ax in (("f", y_ax_f), ("r", y_ax_r)):
            n_sp = min(p["n_spokes"], 8) if R_w < 0.34 else p["n_spokes"]
            d_sp = snap(max(0.32 * d_ax, 2.2 * f, min(t_brace, 0.040)), 0.002)
            r_sp0 = max(0.025, 0.58 * d_sp / float(np.sin(np.pi / n_sp)) + 0.004)
            d_hub = snap(max(1.8 * d_ax, 0.28 * R_w, 2.0 * (r_sp0 + 0.014)), 0.002)
            d_hub = min(d_hub, snap(1.2 * R_w, 0.002))
            w_hub = snap(1.25 * w_rim, 0.002)
            bp.add(PartSpec(f"wheel_hubs_{tag_w}", "hub", "axles", "wood2",
                            {"type": "cyl", "segments": lv["seg"], "size": [d_hub, d_hub, w_hub]},
                            attach="on_axle",
                            pre=T(x_wheel - 0.5 * w_hub, y_ax, z_axle) @ R(0, 90, 0),
                            mirror_ops=["x"], world=np.eye(4)))
            # Spokes: radial array around X + mirror across x=0
            r_sp1 = R_w - 0.45 * t_tire
            L_sp = round(max(0.03, r_sp1 - r_sp0), 4)
            bp.add(PartSpec(
                f"spokes_{tag_w}", "spoke", f"wheel_hubs_{tag_w}", "wood",
                {"type": "cyl", "segments": lv["sp_seg"], "size": [d_sp, d_sp, L_sp]},
                attach="in_wheel",
                pre=T(x_wheel, 0.0, r_sp0),
                arrays=[{"mode": "radial", "count": n_sp, "axis": "x", "angle": 360}],
                mirror_ops=["x"],
                world=T(0.0, y_ax, z_axle),
            ))
            bp.add(PartSpec(f"wheel_rims_{tag_w}", "wheel", f"spokes_{tag_w}", "metal", rim_prim,
                            attach="on_spokes",
                            pre=T(x_wheel, y_ax, z_axle) @ R(0, 90, 0),
                            mirror_ops=["x"], world=np.eye(4)))

    # A-frame uprights & Cross braces ------------------------------------------------------------------------------
    y_piv = -0.06 * L if p["trebuchet"] else -0.08 * L
    z_piv = z_skid + H_up
    y_up_f = -0.34 * L
    y_up_r = 0.28 * L if p["trebuchet"] else 0.24 * L
    z_up0 = z_skid + 0.5 * bh

    # Front upright strut (tilted up & back toward pivot; narrower than skid so never flush)
    bw_f = snap(0.86 * bw, 0.002)
    dy_f, dz_f = y_piv - y_up_f, z_piv - z_up0
    L_uf = round(float(np.hypot(dy_f, dz_f)) + 0.4 * bw, 4)
    ang_f = -float(np.degrees(np.arctan2(dy_f, dz_f)))  # Rx(ang): local +Z -> (0, -sin(ang), cos(ang))
    ufdet = cuts("z", min(lv["cuts"], 3), 0.15, 0.85)
    ufw = fit(max(1.2 * f, 0.14 * bw_f), bw_f, f)
    if lv["bevel"] and ufw:
        ufdet.append(("bevel", {"edges": "all", "width": ufw, "segments": 1}))
    bp.add(PartSpec("uprights_f", "upright", "skids", "wood",
                    {"type": "box", "size": [bw_f, round(0.88 * bw, 4), L_uf]},
                    attach="on_skids", details=ufdet,
                    pre=T(x_skid, y_up_f, z_up0) @ R(ang_f, 0, 0),
                    mirror_ops=["x"], world=np.eye(4)))

    # Rear upright strut (tilted up & forward toward pivot; narrower than uprights_f so never flush)
    bw_r = snap(0.72 * bw, 0.002)
    dy_r, dz_r = y_piv - y_up_r, z_piv - z_up0
    L_ur = round(float(np.hypot(dy_r, dz_r)) + 0.4 * bw, 4)
    ang_r = -float(np.degrees(np.arctan2(dy_r, dz_r)))
    urdet = cuts("z", min(lv["cuts"], 3), 0.15, 0.85)
    urw = fit(max(1.2 * f, 0.14 * bw_r), bw_r, f)
    if lv["bevel"] and urw:
        urdet.append(("bevel", {"edges": "all", "width": urw, "segments": 1}))
    bp.add(PartSpec("uprights_r", "upright", "skids", "wood2",
                    {"type": "box", "size": [bw_r, round(0.76 * bw, 4), L_ur]},
                    attach="on_skids", details=urdet,
                    pre=T(x_skid, y_up_r, z_up0) @ R(ang_r, 0, 0),
                    mirror_ops=["x"], world=np.eye(4)))

    # Cross brace beam below pivot (thin brace between A-frames)
    z_br = z_skid + 0.55 * H_up
    t_rel = (z_br - z_up0) / (z_piv - z_up0)
    y_br_f = y_up_f + t_rel * dy_f
    y_br_r = y_up_r + t_rel * dy_r
    bp.add(PartSpec("cross_brace", "brace", "uprights_f", "wood2",
                    {"type": "box", "size": [round(W, 4), t_brace, round(1.3 * t_brace, 4)]},
                    attach="across_uprights",
                    world=T(0.0, round(y_br_f, 4), round(z_br, 4))))
    if p["x_brace"]:
        bp.add(PartSpec("rear_brace", "brace", "uprights_r", "wood",
                        {"type": "box", "size": [round(W, 4), t_brace, round(1.3 * t_brace, 4)]},
                        attach="across_uprights",
                        world=T(0.0, round(y_br_r, 4), round(z_br, 4))))

    # Pivot axle across apex
    d_piv = snap(max(0.95 * bw, 3.0 * f), 0.002)
    L_piv = round(W + 0.9 * bw, 4)
    bp.add(PartSpec("pivot", "axle", "uprights_f", "metal",
                    {"type": "cyl", "segments": lv["seg"], "size": [d_piv, d_piv, L_piv]},
                    attach="at_apex",
                    world=T(-0.5 * L_piv, y_piv, z_piv) @ R(0, 90, 0)))

    # Throwing arm (tilted 22-62 deg above +Y rear) -----------------------------------------------------------------
    elev = p["arm_elev"]
    arm_tilt_x = -(90.0 - elev)  # R(arm_tilt_x, 0, 0): local +Z points to (0, +cos(elev), +sin(elev))
    arm_w = snap(max(0.85 * bw, 2.8 * f), 0.002)
    arm_t = snap(max(0.75 * bw, 2.5 * f), 0.002)
    L_long = snap(p["arm_len_frac"] * 0.62 * L, 0.02)
    L_short = snap(0.24 * L_long if p["trebuchet"] else 0.16 * L_long, 0.02)
    # Keep short front tip safely above crossbars
    max_short = max(0.18, (z_piv - (z_skid + bh + 0.14)) / max(float(np.sin(np.radians(elev))), 0.25))
    L_short = min(L_short, snap(max_short, 0.02, low=0.14))
    L_arm = round(L_short + L_long, 4)

    arm_frame = T(0.0, y_piv, z_piv) @ R(arm_tilt_x, 0, 0)
    adet = cuts("z", min(lv["cuts"], 3), 0.2, 0.8) + [("taper", {"axis": "z", "factor": 0.72})]
    aw = fit(max(f, 0.12 * arm_t), min(0.72 * arm_w, 0.72 * arm_t), f)
    if lv["bevel"] and aw:
        adet.append(("bevel", {"edges": "all", "width": aw, "segments": 1}))
    bp.add(PartSpec("arm", "arm", "pivot", "arm",
                    {"type": "box", "size": [arm_w, arm_t, L_arm]},
                    attach="on_pivot", details=adet,
                    world=arm_frame @ T(0.0, 0.0, -L_short)))

    # Iron straps / bands along the arm (linear array)
    bp.add(linear_array_part(
        "arm_bands", "band", "arm", "metal",
        {"type": "box", "size": [round(arm_w + 0.012, 4), round(arm_t + 0.012, 4), snap(max(0.04, 2.2 * f), 0.005)]},
        attach="around_arm",
        pre=T(0.0, 0.0, 0.25 * L_long),
        count=3, offset=[0.0, 0.0, 0.28 * L_long],
        world=arm_frame,
    ))

    # Bucket / Sling Cup at high tip of arm (+L_long) --------------------------------------------------------------
    d_cup = snap(max(2.6 * arm_w, 0.10 * L, 4.0 * f), 0.01)
    h_cup = snap(0.55 * d_cup, 0.01)
    # Place cup upright or tilted with the arm so open mouth faces upward
    tip_world = arm_frame @ T(0.0, 0.0, L_long - 0.15 * h_cup)
    cdet = [("taper", {"axis": "z", "factor": 1.30})]
    if lv["pocket"]:
        depth_c = round(0.42 * h_cup, 4)
        ins_c = round(max(f, 0.14 * d_cup), 4)
        cdet.append(("extrude", {"faces": "top", "distance": -depth_c, "inset": ins_c}))
        floor_c = h_cup - depth_c
    else:
        floor_c = h_cup
    bp.add(PartSpec("cup", "bucket", "arm", "wood2",
                    {"type": "cyl", "segments": lv["seg"], "size": [d_cup, d_cup, h_cup]},
                    attach="on_arm_tip", details=cdet,
                    world=T(*tip_world[:3, 3])))

    if p["stone"]:
        d_st = snap(max(0.58 * d_cup, 3.0 * f), 0.005)
        bp.add(PartSpec("projectile", "ammo", "cup", "stone",
                        {"type": "icosphere", "subdiv": lv["ico"], "size": [d_st, round(0.92 * d_st, 4), round(0.95 * d_st, 4)]},
                        attach="in_cup",
                        world=T(tip_world[0, 3], tip_world[1, 3], tip_world[2, 3] + floor_c - 0.003)))

    # Counterweight Hopper (trebuchet style, hanging vertically from short front end) --------------------------------
    if p["trebuchet"]:
        cw_tip = arm_frame @ T(0.0, 0.0, -L_short + 0.05)
        x_tip, y_tip, z_tip = float(cw_tip[0, 3]), float(cw_tip[1, 3]), float(cw_tip[2, 3])
        cw_w = snap(min(0.45 * W, max(0.28, 3.2 * arm_w)), 0.01)
        cw_d = snap(0.82 * cw_w, 0.01)
        cw_h = snap(min(0.45 * (z_tip - z_skid - bh), 0.42 * L), 0.01)
        if cw_h >= 0.16 and z_tip - cw_h - 0.08 > z_skid + bh:
            t_hang = snap(max(0.32 * bw, 2.2 * f, min(t_brace, 0.045)), 0.002)
            L_hang = round(0.60 * cw_h + 0.08, 4)
            x_hang = round(0.46 * cw_w, 4)
            bp.add(PartSpec("cw_axle", "axle", "arm", "metal",
                            {"type": "cyl", "segments": lv["seg"],
                             "size": [round(0.7 * d_piv, 4), round(0.7 * d_piv, 4), round(2.0 * x_hang + 2.0 * t_hang, 4)]},
                            attach="on_arm_front",
                            world=T(-(x_hang + t_hang), y_tip, z_tip) @ R(0, 90, 0)))
            bp.add(PartSpec("cw_hangers", "hanger", "cw_axle", "metal",
                            {"type": "box", "size": [t_hang, round(1.5 * t_hang, 4), L_hang]},
                            attach="hang_from_cw_axle",
                            pre=T(x_hang, y_tip, z_tip - L_hang + 0.02),
                            mirror_ops=["x"], world=np.eye(4)))
            z_box_bot = z_tip - L_hang - 0.45 * cw_h
            bp.add(PartSpec("cw_box", "counterweight", "cw_hangers", "wood2",
                            {"type": "box", "size": [cw_w, cw_d, cw_h]},
                            attach="on_hangers",
                            details=[("taper", {"axis": "z", "factor": 0.85})],
                            world=T(0.0, y_tip, round(z_box_bot, 4))))

    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
