"""mech_walker (scifi_vehicles): armoured bipedal or quadruped sci-fi mech with chained legs (hip -> thigh ->
shin -> foot, knees bent 20-60 deg), central pelvis and torso, optional front cockpit with visor, twin side
weapon pods with linear tube/barrel rows, overhead roll-cage frame (open_frame), and thin dorsal antenna.
3-12 m tall.

Tree: pelvis -> hip -> thigh -> shin -> foot (x2 or x4 via part_mirror="x"); pelvis -> torso -> (cockpit -> visor,
weapon_pods -> tubes, cage_posts -> cage_bar, antenna, backpack).

Flush rule: every limb, socket, pod, barrel and frame strut overlaps with offset dimensions and end planes so no
two parts share a coplanar same-facing surface.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, snap
from ..parts_scifi_a import bevel, cuts, decorrelate, jitter_all, run_sampler

KIND = "mech_walker"
FAMILY = "scifi_vehicles"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "thin", "open_frame", "hierarchy")

BASE = {"hull": "#7E8794", "dark": "#2B2D42", "accent": "#C85A28", "metal": "#A5ADB8", "glass": "#4FB3E8",
        "glow": "#FFB347"}

LEVELS = [
    {"seg": sg, "tcuts": tc, "pcuts": pc, "lcuts": lc, "bev": bv, "lbev": lb, "fbev": fb, "recess": rc, "vents": vt}
    for sg, tc, pc, lc, bv, lb, fb, rc, vt in [
        (8, 0, 0, 0, 0, False, False, False, 0),
        (8, 1, 0, 0, 1, False, False, False, 0),
        (10, 1, 1, 0, 1, False, True, False, 0),
        (10, 2, 1, 1, 1, True, True, True, 0),
        (12, 3, 2, 1, 1, True, True, True, 3),
        (12, 4, 2, 2, 2, True, True, True, 4),
        (14, 6, 3, 3, 2, True, True, True, 6),
        (16, 8, 4, 4, 2, True, True, True, 8),
        (16, 10, 5, 5, 2, True, True, True, 10),
        (16, 14, 6, 6, 2, True, True, True, 12),
        (16, 18, 8, 8, 2, True, True, True, 14),
    ]]
START = {"small": 2, "medium": 7}


def _params(rng, budget, preset):
    decorrelate(rng, preset)
    p = {}
    p["H"] = snap(draw(rng, preset, 6.2, 3.2, 11.6), 0.1)
    p["legs"] = 2 if (preset == "plain" or budget == "small" and chance(rng, 0.7)) else int(rng.choice([2, 2, 4]))
    p["reverse_knee"] = preset != "plain" and chance(rng, 0.45)
    # thigh & shin tilts (degrees around X in leg frame): opposite signs -> knee bend |a1| + |a2| in 24..56 deg
    if preset == "plain":
        p["a1"], p["a2"] = -18.0, 22.0
    else:
        a1 = snap(float(rng.uniform(12.0, 28.0)), 1.0)
        a2 = snap(float(rng.uniform(14.0, 30.0)), 1.0)
        if p["reverse_knee"]:
            p["a1"], p["a2"] = a1, -a2
        else:
            p["a1"], p["a2"] = -a1, a2
    if p["legs"] == 4:  # a spider stance: the knees always point outwards, steeper thighs and flatter shins
        p["reverse_knee"] = False
        p["a1"], p["a2"] = snap(-abs(p["a1"]) - 18.0, 1.0), snap(0.6 * abs(p["a2"]), 1.0)  # -46..-30 and 8..18
    p["leg_frac"] = draw(rng, preset, 0.50, 0.44, 0.56)            # hip height / H
    p["stance"] = draw(rng, preset, 0.13, 0.11, 0.18)              # half hip distance / H (sets the pelvis width)
    p["torso_w"] = draw(rng, preset, 0.26, 0.21, 0.34)             # x H
    p["torso_d"] = draw(rng, preset, 0.26, 0.20, 0.34)             # x H
    p["torso_h"] = draw(rng, preset, 0.28, 0.23, 0.34)             # x H
    p["cockpit"] = preset == "plain" or chance(rng, 0.8)
    p["tubes"] = draw_int(rng, preset, 3, 2, 4)
    p["pod_style"] = "missile" if (preset == "plain" or chance(rng, 0.55)) else "cannon"
    p["backpack"] = preset != "plain" and chance(rng, 0.7)
    p["cage"] = preset == "hard" or preset == "plain" or chance(rng, 0.85)
    p["splay_z"] = snap(float(rng.uniform(36.0, 50.0)), 1.0) if p["legs"] == 4 else 0.0
    colours = jitter_all(rng, preset, BASE, 0.1)
    if preset != "plain" and chance(rng, 0.35):
        colours["hull"], colours["accent"] = colours["accent"], colours["hull"]
    if preset == "hard" or (preset == "varied" and chance(rng, 0.4)):
        colours["metal"] = colours["dark"]
    p["colours"] = colours
    return p


def _add_leg(bp, prefix, parent, p_hip, yaw_deg, a1, a2, l_foot_frac, p, lv, f):
    H = p["H"]
    h_foot = snap(max(0.065 * H, 2.6 * f), 0.01)
    z_ank = 0.65 * h_foot
    w_hip = snap(max(0.075 * H, 2.8 * f), 0.01)
    d_hip = snap(max(0.085 * H, 3.0 * f), 0.01)

    hip_name = f"hip_{prefix}"
    bp.add(PartSpec(hip_name, "hip", parent, "dark",
                    {"type": "cyl", "segments": lv["seg"], "size": [d_hip, d_hip, w_hip]},
                    attach="pelvis_side_sunk",
                    world=T(p_hip[0], p_hip[1], p_hip[2]) @ R(0, 90, yaw_deg) @ T(0, 0, -0.5 * w_hip),
                    part_mirror="x"))

    rot1 = R(0, 0, yaw_deg) @ R(a1, 0, 0)
    rot2 = R(0, 0, yaw_deg) @ R(a2, 0, 0)
    dz_tot = p_hip[2] - z_ank
    L_th = snap(0.52 * dz_tot / np.cos(np.radians(abs(a1))), 0.01)
    p_knee = p_hip + rot1[:3, :3] @ np.array([0.0, 0.0, -L_th])
    L_sh = snap((p_knee[2] - z_ank) / np.cos(np.radians(abs(a2))), 0.01)
    p_ank = p_knee + rot2[:3, :3] @ np.array([0.0, 0.0, -L_sh])

    w_th = snap(max(0.068 * H, 2.6 * f), 0.01)
    d_th = snap(max(0.088 * H, 2.8 * f), 0.01)
    ov_th = snap(0.04 * H, 0.01)
    th_det = [("taper", {"axis": "z", "factor": 0.84})]
    if lv["lbev"]:
        th_det.append(bevel(max(f, snap(0.10 * min(w_th, d_th), 0.005)), 1))
    th_det += cuts(lv["lcuts"], "z", 0.18, 0.82)
    th_name = f"thigh_{prefix}"
    bp.add(PartSpec(th_name, "thigh", hip_name, "hull",
                    {"type": "box", "size": [w_th, d_th, L_th + 2.0 * ov_th]},
                    attach="hip_joint", details=th_det,
                    world=T(*p_knee) @ rot1 @ T(0, 0, -ov_th)))

    w_sh = snap(max(0.052 * H, 2.4 * f), 0.01)
    d_sh = snap(max(0.068 * H, 2.6 * f), 0.01)
    ov_sh = snap(0.03 * H, 0.01)
    sh_det = [("taper", {"axis": "z", "factor": 1.18})]
    if lv["lbev"]:
        sh_det.append(bevel(max(f, snap(0.10 * min(w_sh, d_sh), 0.005)), 1))
    sh_det += cuts(lv["lcuts"], "z", 0.18, 0.82)
    sh_name = f"shin_{prefix}"
    bp.add(PartSpec(sh_name, "shin", th_name, "metal",
                    {"type": "box", "size": [w_sh, d_sh, L_sh + 2.0 * ov_sh]},
                    attach="knee_joint", details=sh_det,
                    world=T(*p_ank) @ rot2 @ T(0, 0, -ov_sh)))

    w_foot = snap(max(0.10 * H, 3.2 * f), 0.01)
    l_foot = snap(max(l_foot_frac * H, 3.8 * f), 0.01)
    foot_det = [("taper", {"axis": "z", "factor": 0.72})]
    if lv["fbev"]:
        foot_det.append(bevel(max(f, snap(0.14 * h_foot, 0.005)), 1, "top_ring"))
    fwd = R(0, 0, yaw_deg)[:3, :3] @ np.array([0.0, -0.14 * l_foot, 0.0])
    foot_ctr = np.array([p_ank[0], p_ank[1], 0.0]) + fwd
    bp.add(PartSpec(f"foot_{prefix}", "foot", sh_name, "dark",
                    {"type": "box", "size": [w_foot, l_foot, h_foot]},
                    attach="ankle_sunk", details=foot_det,
                    world=T(*foot_ctr) @ R(0, 0, yaw_deg)))


def _blueprint(p, budget, lv):
    H = p["H"]
    diag = float(np.linalg.norm([0.75 * H, 0.65 * H, H]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])

    z_hip = snap(p["leg_frac"] * H, 0.01)
    w_tw, d_tw, h_tw = snap(p["torso_w"] * H, 0.01), snap(p["torso_d"] * H, 0.01), snap(p["torso_h"] * H, 0.01)
    w_pelv = snap(max(2.0 * (p["stance"] - 0.03) * H, 3.2 * f), 0.01)
    d_pelv = snap(max(0.84 * d_tw, 3.2 * f), 0.01)
    h_pelv = snap(max(0.12 * H, 3.0 * f), 0.01)
    z_pelv = snap(z_hip - 0.45 * h_pelv, 0.01)

    pdet = [("taper", {"axis": "z", "factor": 0.88})]
    if lv["bev"]:
        pdet.append(bevel(max(f, snap(0.10 * h_pelv, 0.005)), lv["bev"]))
    pdet += cuts(lv["pcuts"], "z", 0.18, 0.82)
    bp.add(PartSpec("pelvis", "pelvis", None, "dark",
                    {"type": "box", "size": [w_pelv, d_pelv, h_pelv]},
                    attach="ground", details=pdet, world=T(0, 0, z_pelv)))

    # Chained legs (2 or 4): pelvis -> hip -> thigh -> shin -> foot (depth 4)
    x_hip = snap(0.5 * w_pelv + 0.03 * H, 0.01)
    if p["legs"] == 2:
        _add_leg(bp, "l", "pelvis", np.array([x_hip, 0.0, z_hip]), 0.0, p["a1"], p["a2"], 0.18, p, lv, f)
    else:
        yf = snap(-0.38 * d_pelv, 0.01)
        yr = snap(0.38 * d_pelv, 0.01)
        _add_leg(bp, "f", "pelvis", np.array([x_hip, yf, z_hip]), p["splay_z"], p["a1"], p["a2"], 0.13, p, lv, f)
        _add_leg(bp, "r", "pelvis", np.array([x_hip, yr, z_hip]), 180.0 - p["splay_z"], p["a1"], p["a2"], 0.13, p, lv, f)

    # Armoured torso stacked into pelvis top
    z_tor = snap(z_pelv + 0.78 * h_pelv, 0.01)
    tdet = [("taper", {"axis": "z", "factor": 0.86})]
    if lv["bev"]:
        tdet.append(bevel(max(f, snap(0.08 * min(w_tw, h_tw), 0.005)), lv["bev"]))
    tdet += cuts(lv["tcuts"], "z", 0.18, 0.82)
    bp.add(PartSpec("torso", "torso", "pelvis", "hull",
                    {"type": "box", "size": [w_tw, d_tw, h_tw]},
                    attach="pelvis_top_sunk", details=tdet, world=T(0, 0, z_tor)))

    # Optional sloped cockpit + visor on torso front
    if p["cockpit"]:
        cw = snap(0.64 * w_tw, 0.01)
        cd = snap(0.38 * d_tw, 0.01)
        ch = snap(0.54 * h_tw, 0.01)
        zc = snap(z_tor + 0.24 * h_tw, 0.01)
        yc = snap(-0.46 * d_tw, 0.01)
        bp.add(PartSpec("cockpit", "cockpit", "torso", "hull",
                        {"type": "box", "size": [cw, cd, ch]},
                        attach="torso_front_sunk",
                        details=[("taper", {"axis": "y", "factor": 0.76})],
                        world=T(0, yc, zc)))
        vw = snap(0.76 * cw * 0.76, 0.01)
        vh = snap(max(0.32 * ch, 2.5 * f), 0.01)
        vd = snap(max(0.24 * cd, 2.5 * f), 0.01)
        bp.add(PartSpec("visor", "window", "cockpit", "glass",
                        {"type": "box", "size": [vw, vd, vh]},
                        attach="cockpit_front_sunk",
                        world=T(0, yc - 0.5 * cd - 0.22 * vd, zc + 0.44 * ch)))

    # Twin side weapon pods (mirror_ops=["x"] -> 1 built part) + linear tube/barrel rows (1 built part)
    pw = snap(max(0.30 * w_tw, 2.8 * f), 0.01)
    pd = snap(0.68 * d_tw if p["pod_style"] == "missile" else 0.85 * d_tw, 0.01)
    ph = snap(max(0.46 * h_tw, 2.8 * f), 0.01)
    xp = snap(0.5 * w_tw + 0.34 * pw, 0.01)
    yp = snap(-0.08 * d_tw, 0.01)
    zp = snap(z_tor + 0.36 * h_tw, 0.01)
    p_det = [("taper", {"axis": "y", "factor": 0.85})]
    if lv["bev"]:
        p_det.append(bevel(max(f, snap(0.10 * min(pw, ph), 0.005)), lv["bev"]))
    pod_pre = T(xp, yp, zp)
    bp.add(PartSpec("pods", "weapon_pod", "torso", "accent",
                    {"type": "box", "size": [pw, pd, ph]},
                    attach="torso_flank_sunk", pre=pod_pre, details=p_det,
                    mirror_ops=["x"], world=np.eye(4)))

    nt = p["tubes"]
    dt = snap(min(0.62 * pw * 0.85 / nt, 0.36 * ph), 0.005)
    dt = max(dt, snap(2.2 * f, 0.005))
    lt = snap(0.28 * pd if p["pod_style"] == "missile" else 0.72 * pd, 0.01)
    pitch = (0.72 * pw * 0.85) / max(nt - 1, 1) if nt > 1 else 0.0
    x_t0 = xp - 0.5 * pitch * (nt - 1)
    y_t0 = yp - 0.5 * pd + 0.35 * lt
    z_t0 = zp + 0.5 * ph
    tdet_b = []
    if lv["recess"] and 0.16 * dt >= 1.5 * f:
        tdet_b.append(("extrude", {"faces": "top", "distance": -round(max(f, 0.12 * lt), 4),
                                   "inset": round(0.18 * dt, 4)}))
    t_arr = [{"mode": "linear", "count": nt, "offset": [pitch, 0.0, 0.0]}] if nt > 1 else []
    bp.add(PartSpec("tubes", "barrel", "pods", "metal",
                    {"type": "cyl", "segments": lv["seg"], "size": [dt, dt, lt]},
                    attach="pod_front_sunk", pre=T(x_t0, y_t0, z_t0) @ R(90, 0, 0),
                    details=tdet_b, arrays=t_arr, mirror_ops=["x"], world=np.eye(4)))

    # Overhead roll-cage / sensor arch on torso top (guarantees clean open_frame + thin)
    if p["cage"]:
        tc = snap(max(0.013 * H, 2.5 * f), 0.005)  # < 0.02 * diag -> thin!
        hc = snap(0.13 * H, 0.01)
        xc = snap(0.32 * w_tw, 0.01)
        yc_g = snap(0.08 * d_tw, 0.01)
        zc_0 = z_tor + h_tw - 0.02 * H
        bp.add(PartSpec("cage_posts", "frame", "torso", "dark",
                        {"type": "box", "size": [tc, tc, hc]},
                        attach="torso_roof_sunk", pre=T(xc, yc_g, zc_0),
                        mirror_ops=["x"], world=np.eye(4)))
        bp.add(PartSpec("cage_bar", "frame", "cage_posts", "dark",
                        {"type": "box", "size": [2.0 * xc + 1.05 * tc, 1.3 * tc, 1.15 * tc]},
                        attach="post_top_sunk", world=T(0, yc_g, zc_0 + hc - 0.45 * tc)))

    # Thin comms antenna (guarantees thin + tilted)
    da = snap(max(0.011 * H, 2.4 * f), 0.002)
    la = snap(0.16 * H, 0.01)
    ant_parent = "cage_bar" if p["cage"] else "torso"
    z_ant = (zc_0 + hc - 0.2 * tc) if p["cage"] else (z_tor + 0.85 * h_tw)
    x_ant = snap(0.22 * w_tw, 0.01)
    y_ant = snap(0.08 * d_tw, 0.01) if p["cage"] else snap(0.28 * d_tw, 0.01)
    bp.add(PartSpec("antenna", "antenna", ant_parent, "metal",
                    {"type": "cyl", "segments": 6, "size": [da, da, la]},
                    attach="roof_sunk",
                    world=T(x_ant, y_ant, z_ant) @ R(14.0, 0, 0)))

    # Optional rear reactor backpack + cooling vent louver row (only when part budget has headroom)
    if p["backpack"] and (budget == "medium" or p["legs"] == 2):
        bw = snap(0.68 * w_tw, 0.01)
        bd = snap(0.32 * d_tw, 0.01)
        bh = snap(0.62 * h_tw, 0.01)
        zb_p = snap(z_tor + 0.20 * h_tw, 0.01)
        yb_p = snap(0.5 * d_tw + 0.25 * bd, 0.01)
        bp_det = [("taper", {"axis": "z", "factor": 0.82})]
        if lv["bev"]:
            bp_det.append(bevel(max(f, snap(0.08 * min(bw, bd), 0.005)), lv["bev"]))
        bp.add(PartSpec("backpack", "hull", "torso", "dark",
                        {"type": "box", "size": [bw, bd, bh]},
                        attach="torso_back_sunk",
                        details=bp_det,
                        world=T(0, yb_p, zb_p)))
    if lv["vents"] and (budget == "medium" or p["legs"] == 2):
        nv = min(lv["vents"], max(2, int(0.46 * h_tw / (2.4 * f))))
        vpitch = (0.48 * h_tw) / max(nv - 1, 1)
        vh_v = max(f, snap(0.45 * vpitch, 0.005))
        vw_v = snap(0.46 * w_tw, 0.01)
        vd_v = snap(max(0.06 * d_tw, 2.2 * f), 0.005)
        y_v = (yb_p + 0.5 * bd - 0.2 * vd_v) if p["backpack"] else (0.5 * d_tw - 0.2 * vd_v)
        z_v0 = (zb_p + 0.12 * bh) if p["backpack"] else (z_tor + 0.18 * h_tw)
        vparent = "backpack" if p["backpack"] else "torso"
        if vpitch > vh_v + f:
            bp.add(PartSpec("vents", "vent", vparent, "metal",
                            {"type": "box", "size": [vw_v, vd_v, vh_v]},
                            attach="rear_sunk",
                            pre=T(0, y_v, z_v0),
                            arrays=[{"mode": "linear", "count": nv, "offset": [0.0, 0.0, vpitch]}],
                            world=np.eye(4)))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    return run_sampler(lambda _: _params(rng, budget, preset), _blueprint, budget, LEVELS, START[budget], cfg)
