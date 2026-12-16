"""utility_robot (scifi_vehicles): boxy machine on wheels or tracks, 1-2 jointed arms (shoulder, upper arm, elbow,
forearm, wrist, thin claw jaws) at 15-75 deg, neck and sensor head with lens, cargo bed with thin rails and
equipment canister, thin antenna whip. 1-4 m.

Tree: chassis -> (undercarriage -> (wheels/track_pods -> wheel_hubs/roadwheels), cargo_bed -> (cargo_rails,
      cargo_pod), antenna, neck -> sensor_head -> (head_dome, sensor_lens),
      shoulder -> upper_arm -> elbow -> forearm -> wrist -> claw_jaws).
"""
import numpy as np

from ..grammar import (Blueprint, PartSpec, R, T, chance, draw, feature_floor, fit_budget,
                       snap, snap_angle)
from ..parts_scifi_b import (aim, apart, ball_res, bevel_op, cuts, distinct, ensure_palette, fit,
                             palette, strut_between, torus_thickness, unique_colour)

KIND = "utility_robot"
FAMILY = "scifi_vehicles"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "thin", "hierarchy")

BASE = {
    "chassis": "#EAB308",
    "trim": "#475569",
    "arm": "#94A3B8",
    "dark": "#1E293B",
    "cargo": "#64748B",
    "lens": "#06B6D4",
}
CHASSIS_TONES = ("#EAB308", "#F97316", "#CBD5E1", "#3B82F6", "#10B981", "#E2E8F0")
TRIM_TONES = ("#475569", "#334155", "#64748B", "#374151")
LENS_TONES = ("#06B6D4", "#E11D48", "#38BDF8", "#10B981")

LEVELS = [
    {"seg": 8, "w_seg": 8, "ball": (8, 4), "rim_min": 3, "rails": 3, "c_cuts": 0, "bevel": 0, "recess": False, "extra": False},
    {"seg": 10, "w_seg": 8, "ball": (8, 4), "rim_min": 4, "rails": 3, "c_cuts": 0, "bevel": 1, "recess": True, "extra": False},
    {"seg": 12, "w_seg": 10, "ball": (12, 6), "rim_min": 4, "rails": 4, "c_cuts": 1, "bevel": 1, "recess": True, "extra": False},
    {"seg": 14, "w_seg": 10, "ball": (12, 8), "rim_min": 4, "rails": 4, "c_cuts": 1, "bevel": 2, "recess": True, "extra": False},
    {"seg": 16, "w_seg": 10, "ball": (16, 12), "rim_min": 6, "rails": 4, "c_cuts": 1, "bevel": 2, "recess": True, "extra": False},
    {"seg": 16, "w_seg": 10, "ball": (12, 12), "rim_min": 6, "rails": 4, "c_cuts": 2, "bevel": 2, "recess": True, "extra": True},
    {"seg": 16, "w_seg": 10, "ball": (16, 14), "rim_min": 8, "rails": 5, "c_cuts": 2, "bevel": 2, "recess": True, "extra": True},
    {"seg": 16, "w_seg": 12, "ball": (16, 16), "rim_min": 8, "rails": 5, "c_cuts": 3, "bevel": 2, "recess": True, "extra": True},
]
START = {"small": 0, "medium": 5}


def _params(rng, budget, preset):
    p = {}
    p["S"] = snap(draw(rng, preset, 2.1, 1.25, 3.6), 0.05)
    p["w_chas_r"] = draw(rng, preset, 0.44, 0.36, 0.54)
    p["d_chas_r"] = draw(rng, preset, 0.68, 0.56, 0.80)
    p["h_chas_r"] = draw(rng, preset, 0.28, 0.22, 0.36)

    if preset == "plain":
        p["drive"] = "wheels"
        p["n_wheels"] = 2
        p["n_arms"] = 2
        p["ua_pitch"] = 30.0
        p["fa_pitch"] = -30.0
        p["ua_yaw"] = 0.0
        p["head_yaw"] = 0.0
    else:
        p["drive"] = str(rng.choice(["wheels", "tracks"]))
        p["n_wheels"] = int(rng.choice([2, 3])) if p["drive"] == "wheels" else int(rng.choice([3, 4]))
        p["n_arms"] = int(rng.choice([1, 2], p=[0.4, 0.6]))
        p["ua_pitch"] = snap_angle(float(rng.uniform(22.5, 60.0)))
        p["fa_pitch"] = snap_angle(float(rng.uniform(-60.0, -22.5)))
        p["ua_yaw"] = snap_angle(float(rng.uniform(-15.0, 15.0)))
        p["head_yaw"] = snap_angle(float(rng.uniform(-30.0, 30.0)))

    p["wheel_r"] = draw(rng, preset, 0.145, 0.115, 0.185)
    p["arm_len_r"] = draw(rng, preset, 0.34, 0.28, 0.42)
    p["thin_scale"] = float(rng.uniform(0.008, 0.015)) if preset == "hard" else draw(rng, preset, 0.013, 0.009, 0.017)

    c = palette(rng, BASE, preset, 0.1)
    if preset != "plain":
        c["chassis"] = palette(rng, {"c": str(rng.choice(CHASSIS_TONES))}, preset, 0.06)["c"]
        c["trim"] = palette(rng, {"t": str(rng.choice(TRIM_TONES))}, preset, 0.06)["t"]
        c["lens"] = palette(rng, {"l": str(rng.choice(LENS_TONES))}, preset, 0.06)["l"]
    used = ["chassis", "trim", "arm", "dark", "cargo", "lens"]
    if preset == "hard":
        c["cargo"] = c["trim"]
    ensure_palette(c, used, (("cargo", "trim"), ("arm", "chassis"), ("trim", "dark")))
    if preset == "hard":
        unique_colour(c, "lens", used, BASE["lens"])
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    S = p["S"]
    w_chas = snap(S * p["w_chas_r"], 0.01)
    d_chas = snap(S * p["d_chas_r"], 0.01)
    h_chas = snap(S * p["h_chas_r"], 0.01)
    d_wh = snap(max(S * p["wheel_r"], 0.22 * h_chas), 0.01)
    L_ua = snap(S * p["arm_len_r"], 0.01)
    L_fa = snap(0.92 * L_ua, 0.01)

    diag = float(np.linalg.norm([max(w_chas * 1.4, S * 0.8), d_chas + L_ua + L_fa, h_chas + d_wh + 0.5 * L_ua]))
    f = feature_floor(diag)
    gap_z = max(0.010, 2.0 * f)
    gap_xy = max(0.010, 2.0 * f)
    thin_t = snap(max(p["thin_scale"] * diag, 1.35 * f), 0.001)
    if 0.017 * diag > 1.35 * f:
        thin_t = min(thin_t, snap(0.016 * diag, 0.001))

    bp = Blueprint(KIND, budget, p["colours"])

    # 1. Undercarriage height and boxy chassis body
    h_uc = snap(max(0.55 * d_wh, 4.0 * f), 0.005)
    z_uc_bot = snap(max(0.28 * d_wh, 2.5 * f), 0.004)
    z_chas = snap(z_uc_bot + 0.72 * h_uc, 0.004)
    z_chas_top = z_chas + h_chas

    w_uc = snap(0.84 * w_chas, 0.01)
    d_uc = snap(0.88 * d_chas, 0.01)

    cdet = bevel_op("top_ring", max(f, 0.12 * min(w_chas, h_chas)), min(w_chas, h_chas), f, min(max(lv["bevel"], 1), 2)) if lv["bevel"] else []
    cc = min(lv["c_cuts"], max(0, int(d_chas / (3.0 * f)) - 1))
    cdet += cuts("y", cc, lo=0.14, hi=0.86)
    bp.add(PartSpec("chassis", "chassis", None, "chassis",
                    {"type": "box", "size": [w_chas, d_chas, h_chas]},
                    attach="ground_chassis", details=cdet, world=T(0, 0, z_chas)))
    z_planes = [0.0, z_uc_bot, z_chas, z_chas_top]

    bp.add(PartSpec("undercarriage", "frame", "chassis", "dark",
                    {"type": "box", "size": [w_uc, d_uc, h_uc]},
                    attach="under_chassis", world=T(0, 0, z_uc_bot)))

    # 2. Drive train touching z = 0: wheels or tracks + hub/roadwheel linear arrays
    nw = p["n_wheels"]
    if p["drive"] == "wheels":
        w_wh = snap(max(0.46 * d_wh, 3.0 * f), 0.004)
        span_w = d_uc - d_wh - max(0.02 * S, 2.0 * f)
        pitch_w = snap(span_w / max(nw - 1, 1), 0.004)
        if pitch_w < d_wh + gap_xy:
            d_wh = snap(max(0.84 * pitch_w, 4.0 * f), 0.004)
        y_w0 = snap(-0.5 * (nw - 1) * pitch_w, 0.004)
        x_w = snap(0.5 * w_uc + 0.35 * w_wh, 0.004)
        z_ax = snap(0.5 * d_wh, 0.004)
        bp.add(PartSpec("wheels", "wheel", "undercarriage", "dark",
                        {"type": "cyl", "segments": lv["w_seg"], "size": [d_wh, d_wh, w_wh]},
                        attach="axle_left_right",
                        pre=T(x_w - 0.5 * w_wh, y_w0, z_ax) @ R(0, 90, 0),
                        arrays=[{"mode": "linear", "count": nw, "offset": [0.0, pitch_w, 0.0]}],
                        mirror_ops=["x"], world=np.eye(4)))
        d_hub = snap(max(0.50 * d_wh, 3.0 * f), 0.004)
        w_hub = snap(max(0.28 * w_wh, 2.5 * f), 0.004)
        bp.add(PartSpec("wheel_hubs", "hub", "wheels", "arm",
                        {"type": "cyl", "segments": lv["w_seg"], "size": [d_hub, d_hub, w_hub]},
                        attach="wheel_outer",
                        pre=T(x_w + 0.30 * w_wh, y_w0, z_ax) @ R(0, 90, 0),
                        arrays=[{"mode": "linear", "count": nw, "offset": [0.0, pitch_w, 0.0]}],
                        mirror_ops=["x"], world=np.eye(4)))
        x_arm_clear = x_w + 0.5 * w_wh + w_hub
    else:
        w_tr = snap(max(0.46 * d_wh, 3.0 * f), 0.004)
        h_tr = snap(d_wh, 0.004)
        d_tr = snap(1.06 * d_chas, 0.01)
        x_tr = snap(0.5 * w_uc + 0.32 * w_tr, 0.004)
        tdet = bevel_op("top_ring", max(f, 0.22 * min(w_tr, h_tr)), min(w_tr, h_tr), f, 1) if lv["bevel"] else []
        bp.add(PartSpec("track_pods", "track", "undercarriage", "dark",
                        {"type": "box", "size": [w_tr, d_tr, h_tr]},
                        attach="track_left_right", pre=T(x_tr, 0.0, 0.0), details=tdet,
                        mirror_ops=["x"], world=np.eye(4)))
        z_planes.append(h_tr)
        d_rw = snap(min(0.68 * h_tr, (0.86 * d_tr) / (nw + 0.35 * (nw - 1))), 0.004)
        d_rw = max(d_rw, snap(3.0 * f, 0.004))
        w_rw = snap(max(0.28 * w_tr, 2.5 * f), 0.004)
        pitch_rw = snap((0.86 * d_tr - d_rw) / max(nw - 1, 1), 0.004)
        y_rw0 = snap(-0.5 * (nw - 1) * pitch_rw, 0.004)
        bp.add(PartSpec("roadwheels", "wheel", "track_pods", "trim",
                        {"type": "cyl", "segments": lv["w_seg"], "size": [d_rw, d_rw, w_rw]},
                        attach="track_side",
                        pre=T(x_tr + 0.32 * w_tr, y_rw0, 0.48 * h_tr) @ R(0, 90, 0),
                        arrays=[{"mode": "linear", "count": nw, "offset": [0.0, pitch_rw, 0.0]}],
                        mirror_ops=["x"], world=np.eye(4)))
        x_arm_clear = x_tr + 0.5 * w_tr + w_rw

    # 3. Rear cargo bed + linear thin cargo rails + compact equipment pod (1-shell details for medium)
    bs_, br_ = lv["ball"]
    d_bed = snap(0.46 * d_chas, 0.01)
    w_bed = snap(0.86 * w_chas, 0.01)
    h_bed = snap(max(0.22 * h_chas, 3.0 * f), 0.004)
    y_bed = snap(0.5 * d_chas - 0.5 * d_bed - max(0.03 * d_chas, gap_xy), 0.004)
    z_bed = snap(z_chas_top - 0.20 * h_bed, 0.004)
    bp.add(PartSpec("cargo_bed", "cargo_bed", "chassis", "trim",
                    {"type": "box", "size": [w_bed, d_bed, h_bed]},
                    attach="top_rear", world=T(0, y_bed, z_bed)))
    z_bed_top = z_bed + h_bed

    # Thin cargo rails along sides + back edge (linear array of thin rack fins)
    nr = lv["rails"]
    h_rail = snap(max(0.45 * h_chas, 3.5 * f), 0.004)
    L_post = snap(max(0.12 * d_bed, 2.5 * f), 0.003)
    pitch_r = snap((0.88 * d_bed - L_post) / max(nr - 1, 1), 0.004)
    y_r0 = snap(y_bed - 0.5 * (nr - 1) * pitch_r, 0.004)
    x_r = snap(0.46 * w_bed, 0.004)
    bp.add(PartSpec("cargo_rails", "rail", "cargo_bed", "arm",
                    {"type": "box", "size": [thin_t, L_post, h_rail]},
                    attach="cargo_posts", pre=T(x_r, y_r0, z_bed_top - 0.15 * h_rail),
                    arrays=[{"mode": "linear", "count": nr, "offset": [0.0, pitch_r, 0.0]}],
                    mirror_ops=["x"], world=np.eye(4)))

    # Compact cylindrical/spherical equipment canister inside cargo bed
    d_pod = snap(min(0.56 * w_bed, 0.62 * d_bed), 0.005)
    h_pod = snap(max(0.48 * h_chas, 4.0 * f), 0.004)
    ps_, pr_ = ball_res(min(d_pod, h_pod), bs_, br_, f)
    bp.add(PartSpec("cargo_pod", "tank", "cargo_bed", "cargo",
                    {"type": "uvsphere", "segments": ps_, "rings": pr_, "size": [d_pod, 0.72 * d_bed, h_pod]},
                    attach="in_cargo_bed", world=T(0, y_bed, z_bed_top - 0.18 * h_pod)))

    # Rear antenna whip (thin + tilted)
    L_ant = snap(max(0.85 * h_chas, 0.20 * S), 0.01)
    bp.add(PartSpec("antenna", "antenna", "chassis", "dark",
                    {"type": "cyl", "segments": 6, "size": [thin_t, thin_t, L_ant]},
                    attach="rear_top",
                    world=T(-0.34 * w_chas, 0.44 * d_chas, z_chas_top - 0.12 * L_ant) @ R(15.0, -7.5, 0)))

    # 4. Neck + sensor head + dome + sensor lens (hierarchy + small colour)
    y_head = snap(-0.24 * d_chas, 0.01)
    d_neck = snap(max(0.24 * w_chas, 3.5 * f), 0.004)
    h_neck = snap(max(0.30 * h_chas, 3.5 * f), 0.004)
    sink_n = min(0.25 * h_neck, 0.20 * h_chas)
    rot_head = R(0, 0, p["head_yaw"])
    bp.add(PartSpec("neck", "neck", "chassis", "trim",
                    {"type": "cyl", "segments": lv["seg"], "size": [d_neck, d_neck, h_neck]},
                    attach="front_deck", world=T(0, y_head, z_chas_top - sink_n) @ rot_head))

    if lv["extra"]:
        h_col = snap(max(0.28 * h_neck, 2.8 * f), 0.004)
        d_col = snap(d_neck + 0.75 * h_col, 0.004)
        bp.add(PartSpec("neck_collar", "flange", "neck", "dark",
                        {"type": "torus", "segments": lv["seg"], "minor_segments": lv["rim_min"],
                         "thickness": torus_thickness(0.84), "size": [d_col, d_col, h_col]},
                        attach="neck_ring", world=T(0, y_head, z_chas_top + 0.15 * h_neck) @ rot_head))

    z_head = z_chas_top - sink_n + h_neck - 0.12 * h_neck
    w_hd = snap(max(0.54 * w_chas, 1.5 * d_neck, 4.5 * f), 0.005)
    d_hd = snap(max(0.46 * d_chas, 4.5 * f), 0.005)
    h_hd = snap(max(0.42 * h_chas, 4.0 * f), 0.005)
    hd_det = bevel_op("all", max(f, 0.14 * min(w_hd, d_hd, h_hd)), min(w_hd, d_hd, h_hd), f, min(max(lv["bevel"], 1), 2)) if lv["bevel"] else []
    head_world = T(0, y_head, z_head) @ rot_head
    bp.add(PartSpec("sensor_head", "head", "neck", "chassis",
                    {"type": "box", "size": [w_hd, d_hd, h_hd]},
                    attach="neck_top", details=hd_det, world=head_world))

    if lv["extra"]:
        d_hdome = snap(min(0.68 * w_hd, 0.68 * d_hd), 0.004)
        h_hdome = snap(max(0.42 * h_hd, 3.2 * f), 0.004)
        hs_, hr_ = ball_res(min(d_hdome, h_hdome), bs_, br_, f)
        bp.add(PartSpec("head_dome", "dome", "sensor_head", "trim",
                        {"type": "uvsphere", "segments": hs_, "rings": hr_, "size": [d_hdome, d_hdome, h_hdome]},
                        attach="head_top", local=T(0, 0, h_hd - 0.18 * h_hdome)))

    d_eye = snap(min(0.55 * min(w_hd, h_hd), max(0.22 * w_hd, 3.0 * f)), 0.004)
    l_eye = snap(max(0.16 * d_hd, 2.5 * f), 0.003)
    bp.add(PartSpec("sensor_lens", "lens", "sensor_head", "lens",
                    {"type": "cyl", "segments": lv["seg"], "size": [d_eye, d_eye, l_eye]},
                    attach="head_front",
                    local=T(0, -0.5 * d_hd + 0.35 * l_eye, 0.50 * h_hd) @ R(90, 0, 0)))

    # 5. Jointed manipulator arm(s): shoulder -> upper_arm -> elbow -> forearm -> wrist -> claw_jaws
    n_arms = p["n_arms"]
    arm_mir = "x" if n_arms == 2 else "none"
    d_arm = snap(max(0.058 * S, 3.2 * f), 0.004)
    r_joint = snap(0.75 * d_arm, 0.003)
    x_sh = snap(0.5 * w_chas + 0.45 * r_joint, 0.004)
    y_sh = snap(-0.34 * d_chas, 0.004)
    z_sh = snap(z_chas + 0.68 * h_chas, 0.004)
    P_sh = np.array([x_sh, y_sh, z_sh], dtype=float)

    yaw_r = np.radians(p["ua_yaw"])
    p1_r = np.radians(p["ua_pitch"])
    dir_ua = np.array([np.sin(yaw_r) * np.cos(p1_r), -np.cos(yaw_r) * np.cos(p1_r), np.sin(p1_r)], dtype=float)
    dir_ua = dir_ua / np.linalg.norm(dir_ua)
    P_el = P_sh + L_ua * dir_ua

    # Ensure wrist stays comfortably above ground and in front of chassis
    p2_deg = p["fa_pitch"]
    p2_r = np.radians(p2_deg)
    dir_fa = np.array([0.0, -np.cos(p2_r), np.sin(p2_r)], dtype=float)
    P_wr = P_el + L_fa * dir_fa
    min_wr_z = max(0.32 * d_wh + 0.16 * S, 6.0 * f)
    if P_wr[2] < min_wr_z:
        sin_p2 = np.clip((min_wr_z - P_el[2]) / L_fa, -0.95, -0.26)
        dir_fa = np.array([0.0, -np.sqrt(max(0.01, 1.0 - sin_p2 * sin_p2)), sin_p2], dtype=float)
        P_wr = P_el + L_fa * dir_fa

    js_, jr_ = ball_res(2.0 * r_joint, bs_, max(4, br_ - 2), f)
    d_j = snap(2.0 * r_joint, 0.003)
    bp.add(PartSpec("shoulder", "joint", "chassis", "trim",
                    {"type": "uvsphere", "segments": js_, "rings": jr_, "size": [d_j, d_j, d_j]},
                    attach="shoulder_mount", world=T(*P_sh) @ T(0, 0, -0.5 * d_j),
                    part_mirror=arm_mir))

    ua_len, ua_pose = strut_between(P_sh, P_el, d_arm, sink=0.0)
    bp.add(PartSpec("upper_arm", "arm", "shoulder", "arm",
                    {"type": "cyl", "segments": max(8, lv["w_seg"]), "size": [d_arm, d_arm, ua_len]},
                    attach="shoulder_joint", world=ua_pose))

    bp.add(PartSpec("elbow", "joint", "upper_arm", "dark",
                    {"type": "uvsphere", "segments": js_, "rings": jr_, "size": [d_j, d_j, d_j]},
                    attach="elbow_joint", world=T(*P_el) @ T(0, 0, -0.5 * d_j)))

    d_fa = snap(max(0.84 * d_arm, 3.0 * f), 0.003)
    fa_len, fa_pose = strut_between(P_el, P_wr, d_fa, sink=0.0)
    bp.add(PartSpec("forearm", "arm", "elbow", "arm",
                    {"type": "cyl", "segments": max(8, lv["w_seg"]), "size": [d_fa, d_fa, fa_len]},
                    attach="elbow_joint", world=fa_pose))

    gap_jaw = snap(max(0.65 * d_fa, thin_t + gap_xy), 0.003)
    d_wr = snap(max(1.45 * d_fa, (gap_jaw + thin_t + 2.4 * gap_xy) / 0.90, 3.2 * f), 0.003)
    h_wr = snap(max(0.85 * d_wr, 3.2 * f), 0.003)
    wr_aim = T(*P_wr) @ aim(dir_fa)
    bp.add(PartSpec("wrist", "wrist", "forearm", "trim",
                    {"type": "cyl", "segments": max(8, lv["w_seg"]), "size": [d_wr, d_wr, h_wr]},
                    attach="forearm_tip", world=wr_aim @ T(0, 0, -0.35 * h_wr)))

    # Thin claw jaws projecting from wrist (linear array of 2 blades strictly inside wrist sides)
    L_claw = snap(max(0.34 * L_fa, 4.0 * f), 0.004)
    w_jaw = snap(min(0.48 * d_wr, max(0.34 * d_wr, 2.5 * f)), 0.003)
    jaw_pre = T(-0.5 * gap_jaw, 0.0, 0.25 * h_wr)
    bp.add(PartSpec("claw_jaws", "claw", "wrist", "dark",
                    {"type": "box", "size": [thin_t, w_jaw, L_claw]},
                    attach="wrist_tip", pre=jaw_pre,
                    arrays=[{"mode": "linear", "count": 2, "offset": [gap_jaw, 0.0, 0.0]}],
                    world=wr_aim))

    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
