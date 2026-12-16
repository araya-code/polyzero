"""planetary_rover (scifi_vehicles): wheeled exploration rover with a bevelled equipment chassis, 4-8 wheels in
rows on an open rocker-bogie suspension frame (diagonal struts + bogie beam + drop struts + axles + hubs),
sensor mast with boxy camera head and twin lenses, whip antenna, tilted thin solar panel on support struts, and
optional comms dish. 2-6 m long.

Tree: chassis -> susp_pivot -> strut_f -> bogie_bar -> drop_struts -> axles -> wheels -> hubs; chassis -> mast ->
cam_head -> lenses; chassis -> solar_struts -> solar_panel (-> solar_ribs); chassis -> antenna, (dish_mast -> dish).

Flush rule: every strut, axle, wheel, hub, mast, lens and panel overlaps with offset dimensions and end planes so
no two parts share a coplanar same-facing surface.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, snap
from ..parts_scifi_a import bevel, cuts, decorrelate, jitter_all, run_sampler

KIND = "planetary_rover"
FAMILY = "scifi_vehicles"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "thin", "open_frame", "hierarchy")

BASE = {"hull": "#D9D4C7", "dark": "#2B2D42", "metal": "#8E96A3", "solar": "#224B8E", "accent": "#D4882A",
        "glass": "#5EC8F2"}

LEVELS = [
    {"wseg": ws, "mseg": ms, "cuts": cc, "bev": bv, "wbev": wb, "ribs": rb}
    for ws, ms, cc, bv, wb, rb in [
        (8, 6, 0, False, False, 0),
        (10, 6, 1, True, False, 0),
        (12, 8, 1, True, True, 0),
        (12, 8, 2, True, True, 2),
        (14, 10, 3, True, True, 3),
        (16, 10, 4, True, True, 4),
        (16, 12, 6, True, True, 5),
        (16, 12, 10, True, True, 6),
        (16, 16, 14, True, True, 8),
        (16, 16, 20, True, True, 10),
    ]]
START = {"small": 2, "medium": 6}


def _params(rng, budget, preset):
    decorrelate(rng, preset)
    p = {}
    p["L"] = snap(draw(rng, preset, 3.8, 2.2, 5.8), 0.05)
    p["n_axle"] = draw_int(rng, preset, 3, 2, 4)                     # 4, 6 or 8 wheels
    p["W_c"] = snap(p["L"] * draw(rng, preset, 0.40, 0.34, 0.48), 0.01)
    p["H_c"] = snap(p["L"] * draw(rng, preset, 0.16, 0.12, 0.22), 0.01)
    p["L_c"] = snap(p["L"] * draw(rng, preset, 0.64, 0.56, 0.72), 0.01)
    max_dw = 0.70 * p["L"] / p["n_axle"]
    p["dw"] = snap(min(max_dw, p["L"] * draw(rng, preset, 0.18, 0.14, 0.22)), 0.01)
    p["clear"] = draw(rng, preset, 0.65, 0.45, 0.95)                # belly clearance / dw
    p["panel_tilt"] = snap(float(rng.uniform(16.0, 36.0)) if preset != "plain" else 24.0, 0.5)
    p["panel_w"] = draw(rng, preset, 1.35, 1.10, 1.65)              # x W_c
    p["panel_d"] = draw(rng, preset, 0.42, 0.34, 0.52)              # x L_c
    p["mast_h"] = draw(rng, preset, 0.26, 0.18, 0.36)               # x L
    p["dish"] = preset != "plain" and chance(rng, 0.55)
    p["dish_tilt"] = snap(float(rng.uniform(22.0, 48.0)), 1.0)
    colours = jitter_all(rng, preset, BASE, 0.1)
    if preset != "plain" and chance(rng, 0.35):
        colours["hull"], colours["accent"] = colours["accent"], colours["hull"]
    if preset == "hard" or (preset == "varied" and chance(rng, 0.4)):
        colours["metal"] = colours["dark"]
    p["colours"] = colours
    return p


def _blueprint(p, budget, lv):
    L, W_c, H_c, L_c, dw = p["L"], p["W_c"], p["H_c"], p["L_c"], p["dw"]
    rw = dw / 2.0
    diag = float(np.linalg.norm([W_c * 1.8, L, (rw + H_c + p["mast_h"] * L)]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])

    z_c = snap(rw + p["clear"] * dw, 0.01)
    cdet = [("taper", {"axis": "z", "factor": 0.90})]
    if lv["bev"]:
        cdet.append(bevel(max(f, snap(0.08 * min(W_c, H_c), 0.005)), 1))
    cdet += cuts(lv["cuts"], "y", 0.18, 0.82)
    bp.add(PartSpec("chassis", "chassis", None, "hull",
                    {"type": "box", "size": [W_c, L_c, H_c]},
                    attach="ground", details=cdet, world=T(0, 0, z_c)))

    # Rocker-bogie open suspension frame + 4/6/8 wheels (depth 4+, open_frame, array, tilted)
    n_ax = p["n_axle"]
    tw = snap(max(0.46 * dw, 3.0 * f), 0.005)
    x_w = snap(0.5 * W_c + 0.16 * L, 0.01)
    x_susp = snap(x_w - 0.5 * tw - 0.03 * L, 0.01)
    t_str = snap(max(0.022 * L, 2.5 * f), 0.005)
    y_w0 = snap(-0.37 * L, 0.01)
    y_w1 = snap(0.37 * L, 0.01)
    pitch = (y_w1 - y_w0) / (n_ax - 1)
    z_piv = snap(z_c + 0.45 * H_c, 0.01)

    # ends inside the struts (half width 0.46-0.5 t_str), never on their outer face, also after the 1 cm snap
    piv_len = snap(x_susp - 0.42 * W_c + 0.2 * t_str, 0.01)
    d_piv = snap(max(1.4 * t_str, 2.8 * f), 0.005)
    bp.add(PartSpec("susp_pivot", "suspension", "chassis", "dark",
                    {"type": "cyl", "segments": lv["mseg"], "size": [d_piv, d_piv, piv_len]},
                    attach="chassis_flank_sunk",
                    pre=T(0.42 * W_c, 0.0, z_piv) @ R(0, 90, 0),
                    mirror_ops=["x"], world=np.eye(4)))

    L_st = float(np.hypot(abs(y_w0), z_piv - rw))
    ang_st = float(np.degrees(np.arctan2(abs(y_w0), z_piv - rw)))
    ov_st = snap(0.018 * L, 0.005)
    bp.add(PartSpec("strut_f", "suspension", "susp_pivot", "metal",
                    {"type": "box", "size": [t_str, t_str, L_st + 2.0 * ov_st]},
                    attach="pivot_to_front_axle",
                    pre=T(x_susp, y_w0, rw) @ R(-ang_st, 0, 0) @ T(0, 0, -ov_st),
                    mirror_ops=["x"], world=np.eye(4)))
    bp.add(PartSpec("strut_r", "suspension", "susp_pivot", "metal",
                    {"type": "box", "size": [0.92 * t_str, 0.92 * t_str, L_st + 2.0 * ov_st]},
                    attach="pivot_to_rear_axle",
                    pre=T(x_susp, y_w1, rw) @ R(ang_st, 0, 0) @ T(0, 0, -ov_st),
                    mirror_ops=["x"], world=np.eye(4)))

    z_bog = snap(rw + 0.44 * (z_piv - rw), 0.01)
    l_bog = snap((y_w1 - y_w0) + 1.2 * t_str, 0.01)
    bp.add(PartSpec("bogie_bar", "suspension", "strut_f", "dark",
                    {"type": "box", "size": [1.15 * t_str, l_bog, 1.15 * t_str]},
                    attach="bogie_crossbar",
                    pre=T(x_susp, 0.0, z_bog),
                    mirror_ops=["x"], world=np.eye(4)))

    drop_h = snap(z_bog - rw + 0.6 * t_str, 0.01)
    bp.add(PartSpec("drop_struts", "suspension", "bogie_bar", "metal",
                    {"type": "box", "size": [0.85 * t_str, 0.85 * t_str, drop_h]},
                    attach="bogie_drop",
                    pre=T(x_susp, y_w0, rw - 0.1 * t_str),
                    arrays=[{"mode": "linear", "count": n_ax, "offset": [0.0, pitch, 0.0]}],
                    mirror_ops=["x"], world=np.eye(4)))

    ax_len = snap(x_w - x_susp + 0.35 * tw, 0.01)
    d_ax = snap(max(1.15 * t_str, 2.6 * f), 0.005)
    bp.add(PartSpec("axles", "axle", "drop_struts", "dark",
                    {"type": "cyl", "segments": lv["mseg"], "size": [d_ax, d_ax, ax_len]},
                    attach="axle_stub",
                    pre=T(x_susp - 0.3 * t_str, y_w0, rw) @ R(0, 90, 0),
                    arrays=[{"mode": "linear", "count": n_ax, "offset": [0.0, pitch, 0.0]}],
                    mirror_ops=["x"], world=np.eye(4)))

    wdet = [bevel(max(f, snap(0.09 * tw, 0.005)), 1)] if lv["wbev"] else []
    bp.add(PartSpec("wheels", "wheel", "axles", "dark",
                    {"type": "cyl", "segments": lv["wseg"], "size": [dw, dw, tw]},
                    attach="wheel_hub",
                    pre=T(x_w - 0.5 * tw, y_w0, rw) @ R(0, 90, 0),
                    details=wdet,
                    arrays=[{"mode": "linear", "count": n_ax, "offset": [0.0, pitch, 0.0]}],
                    mirror_ops=["x"], world=np.eye(4)))

    dhub = snap(0.48 * dw, 0.005)
    thub = snap(max(0.32 * tw, 2.5 * f), 0.005)
    bp.add(PartSpec("hubs", "hub", "wheels", "accent",
                    {"type": "cyl", "segments": lv["mseg"], "size": [dhub, dhub, thub]},
                    attach="wheel_outer",
                    pre=T(x_w + 0.5 * tw - 0.45 * thub, y_w0, rw) @ R(0, 90, 0),
                    arrays=[{"mode": "linear", "count": n_ax, "offset": [0.0, pitch, 0.0]}],
                    mirror_ops=["x"], world=np.eye(4)))

    # Sensor mast + boxy pan-cam head + twin glass lenses
    hm = snap(p["mast_h"] * L, 0.01)
    dm = snap(max(0.032 * L, 2.6 * f), 0.005)
    xm = snap(-0.18 * W_c, 0.01)
    ym = snap(-0.34 * L_c, 0.01)
    zm = z_c + 0.82 * H_c
    bp.add(PartSpec("mast", "mast", "chassis", "metal",
                    {"type": "cyl", "segments": lv["mseg"], "size": [dm, dm, hm]},
                    attach="deck_sunk", world=T(xm, ym, zm)))

    w_cam = snap(max(0.14 * L, 3.2 * f), 0.01)
    d_cam = snap(max(0.08 * L, 2.8 * f), 0.01)
    h_cam = snap(max(0.07 * L, 2.8 * f), 0.01)
    z_cam = zm + hm - 0.25 * h_cam
    cam_det = [bevel(max(f, snap(0.12 * min(d_cam, h_cam), 0.005)), 1)] if lv["bev"] else []
    bp.add(PartSpec("cam_head", "sensor_head", "mast", "hull",
                    {"type": "box", "size": [w_cam, d_cam, h_cam]},
                    attach="mast_top_sunk", details=cam_det, world=T(xm, ym, z_cam)))

    dl = snap(max(0.38 * h_cam, 2.2 * f), 0.005)
    tl = snap(max(0.30 * d_cam, 2.2 * f), 0.005)
    pitch_l = snap(0.46 * w_cam, 0.005)
    bp.add(PartSpec("lenses", "lens", "cam_head", "glass",
                    {"type": "cyl", "segments": lv["mseg"], "size": [dl, dl, tl]},
                    attach="cam_front_sunk",
                    pre=T(xm - 0.5 * pitch_l, ym - 0.5 * d_cam + 0.35 * tl, z_cam + 0.5 * h_cam) @ R(90, 0, 0),
                    arrays=[{"mode": "linear", "count": 2, "offset": [pitch_l, 0.0, 0.0]}],
                    world=np.eye(4)))

    # Tilted thin solar panel on twin support struts (thin + tilted + open_frame)
    w_pan = snap(p["panel_w"] * W_c, 0.01)
    d_pan = snap(p["panel_d"] * L_c, 0.01)
    t_pan = snap(max(0.012 * L, 2.5 * f), 0.002)     # < 0.02 * diag -> thin!
    hs = snap(max(0.09 * L, 3.0 * f), 0.01)
    ts = snap(max(0.018 * L, 2.5 * f), 0.005)
    xs = snap(0.28 * W_c, 0.01)
    ys = snap(0.26 * L_c, 0.01)
    zs = z_c + 0.85 * H_c
    bp.add(PartSpec("solar_struts", "strut", "chassis", "metal",
                    {"type": "box", "size": [ts, ts, hs]},
                    attach="rear_deck_sunk", pre=T(xs, ys, zs), mirror_ops=["x"], world=np.eye(4)))

    zp_pan = zs + hs - 0.2 * t_pan
    pan_pose = T(0, ys, zp_pan) @ R(p["panel_tilt"], 0, 0)
    bp.add(PartSpec("solar_panel", "solar_panel", "solar_struts", "solar",
                    {"type": "box", "size": [w_pan, d_pan, t_pan]},
                    attach="strut_top_sunk", world=pan_pose))

    if lv["ribs"]:
        nr = min(lv["ribs"], max(2, int(w_pan / (3.0 * f))))
        rpitch = (0.86 * w_pan) / max(nr - 1, 1)
        tr = snap(max(0.009 * L, 2.2 * f), 0.002)
        if rpitch > tr + 1.5 * f:
            bp.add(PartSpec("solar_ribs", "rib", "solar_panel", "metal",
                            {"type": "box", "size": [tr, 0.90 * d_pan, 0.55 * t_pan]},
                            attach="panel_top_sunk",
                            pre=T(-0.43 * w_pan, 0.0, 0.75 * t_pan),
                            arrays=[{"mode": "linear", "count": nr, "offset": [rpitch, 0.0, 0.0]}],
                            world=pan_pose))

    # Whip antenna (thin)
    da = snap(max(0.010 * L, 2.4 * f), 0.002)         # < 0.02 * diag -> thin!
    la = snap(0.26 * L, 0.01)
    bp.add(PartSpec("antenna", "antenna", "chassis", "metal",
                    {"type": "cyl", "segments": 6, "size": [da, da, la]},
                    attach="rear_corner_sunk",
                    world=T(0.36 * W_c, 0.40 * L_c, z_c + 0.85 * H_c) @ R(8.0, 0, 0)))

    # Optional comms dish on deck
    if p["dish"]:
        ddm = snap(max(0.018 * L, 2.5 * f), 0.005)
        hdm = snap(0.11 * L, 0.01)
        xd, yd = snap(0.22 * W_c, 0.01), snap(-0.12 * L_c, 0.01)
        zd = z_c + 0.84 * H_c
        bp.add(PartSpec("dish_mast", "mast", "chassis", "dark",
                        {"type": "cyl", "segments": 6, "size": [ddm, ddm, hdm]},
                        attach="deck_sunk", world=T(xd, yd, zd)))
        ddish = snap(0.14 * L, 0.01)
        hdish = snap(0.045 * L, 0.005)
        bp.add(PartSpec("dish", "dish", "dish_mast", "hull",
                        {"type": "cone", "segments": lv["mseg"], "size": [ddish, ddish, hdish]},
                        attach="dish_top_sunk",
                        world=T(xd, yd, zd + hdm) @ R(p["dish_tilt"], 0, 0) @ T(0, 0, -0.35 * hdish) @ R(180, 0, 0)))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    return run_sampler(lambda _: _params(rng, budget, preset), _blueprint, budget, LEVELS, START[budget], cfg)
