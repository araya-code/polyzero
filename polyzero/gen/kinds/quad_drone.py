"""quad_drone (scifi_vehicles): central body, 4-8 arms in a radial ring, motor pods, rotor hubs, thin blades
or discs, optional torus rotor guards, camera pod under the belly, and landing skids (vertical struts + horizontal
skid rails forming closed side loops). 0.3-3 m across.

Tree: body -> canopy; body -> arms -> motors -> rotor_hubs -> blades; arms -> guards;
      body -> skid_struts -> skid_rails; body -> cam_mount -> cam_body -> cam_lens.
"""
import numpy as np

from ..grammar import (Blueprint, PartSpec, R, T, apothem, chance, draw, draw_int, feature_floor, fit_budget,
                       snap)
from ..parts_scifi_b import bevel_op, cuts, distinct, ensure_palette, fit, palette, torus_radii, torus_thickness, unique_colour

KIND = "quad_drone"
FAMILY = "scifi_vehicles"
BUDGETS = ("tiny", "small")
TAGS = ("array", "thin", "axisym", "open_frame", "hierarchy")

BASE = {
    "body": "#E2E6EC",
    "canopy": "#3B82F6",
    "arm": "#475569",
    "accent": "#E11D48",
    "dark": "#1E293B",
    "rotor": "#94A3B8",
    "lens": "#F59E0B",
}
BODY_TONES = ("#E2E6EC", "#CBD5E1", "#334155", "#D97706", "#4F46E5", "#64748B")
ACCENT_TONES = ("#E11D48", "#F59E0B", "#10B981", "#06B6D4", "#EF4444")
LENS_TONES = ("#F59E0B", "#10B981", "#EF4444", "#38BDF8")

LEVELS = [
    {"body_seg": 8, "mot_seg": 4, "guard_seg": 6, "guard_min": 3, "blade_seg": 4, "arm_cuts": 0, "bevel": False, "hubs": False},
    {"body_seg": 8, "mot_seg": 4, "guard_seg": 6, "guard_min": 3, "blade_seg": 6, "arm_cuts": 0, "bevel": False, "hubs": True},
    {"body_seg": 8, "mot_seg": 6, "guard_seg": 8, "guard_min": 4, "blade_seg": 8, "arm_cuts": 0, "bevel": True, "hubs": True},
    {"body_seg": 12, "mot_seg": 8, "guard_seg": 8, "guard_min": 4, "blade_seg": 8, "arm_cuts": 1, "bevel": True, "hubs": True},
    {"body_seg": 12, "mot_seg": 8, "guard_seg": 10, "guard_min": 4, "blade_seg": 12, "arm_cuts": 2, "bevel": True, "hubs": True},
    {"body_seg": 16, "mot_seg": 12, "guard_seg": 12, "guard_min": 4, "blade_seg": 12, "arm_cuts": 3, "bevel": True, "hubs": True},
    {"body_seg": 16, "mot_seg": 12, "guard_seg": 14, "guard_min": 6, "blade_seg": 16, "arm_cuts": 4, "bevel": True, "hubs": True},
    {"body_seg": 16, "mot_seg": 16, "guard_seg": 16, "guard_min": 6, "blade_seg": 16, "arm_cuts": 6, "bevel": True, "hubs": True},
]
START = {"tiny": 2, "small": 4}


def _params(rng, budget, preset):
    p = {}
    if preset == "hard":
        p["S"] = snap(float(rng.uniform(0.85, 2.7)), 0.02)
    else:
        p["S"] = snap(draw(rng, preset, 1.2, 0.35, 2.8), 0.02)
    if preset == "plain":
        p["n_arms"] = 4
    elif budget == "tiny":
        p["n_arms"] = int(rng.choice([4, 6], p=[0.65, 0.35])) if preset == "hard" else int(rng.choice([4, 6]))
    elif preset == "hard":
        p["n_arms"] = int(rng.choice([4, 6, 8], p=[0.05, 0.05, 0.90]))
    else:
        p["n_arms"] = int(rng.choice([4, 6, 8]))
    if preset == "plain":
        p["guards"] = (budget == "small")
    elif budget == "tiny":
        p["guards"] = (p["n_arms"] == 4) and (preset == "hard" or chance(rng, 0.6))
    else:
        p["guards"] = True if preset == "hard" else chance(rng, 0.75)

    p["body_shape"] = "box" if preset == "plain" else ("cyl" if (preset == "hard" or chance(rng, 0.55)) else "box")
    p["body_r"] = draw(rng, preset, 0.15, 0.12, 0.18)
    p["body_aspect"] = 1.0 if p["body_shape"] == "cyl" else draw(rng, preset, 1.32, 1.1, 1.55)
    p["body_h"] = draw(rng, preset, 0.095, 0.07, 0.13)
    p["arm_style"] = "box" if preset == "plain" else str(rng.choice(["box", "cyl"]))
    p["arm_w"] = draw(rng, preset, 0.042, 0.030, 0.058)
    p["arm_h"] = draw(rng, preset, 0.028, 0.020, 0.040)
    p["blade_style"] = "blade" if preset == "plain" else str(rng.choice(["blade", "disc"]))
    p["skid_h"] = draw(rng, preset, 0.16, 0.12, 0.22) if preset != "hard" else float(rng.uniform(0.16, 0.24))
    p["cam_on"] = True if preset != "hard" else chance(rng, 0.85)
    p["thin_scale"] = float(rng.uniform(0.008, 0.015)) if preset == "hard" else draw(rng, preset, 0.014, 0.010, 0.018)

    c = palette(rng, BASE, preset, 0.1)
    if preset != "plain":
        c["body"] = palette(rng, {"b": str(rng.choice(BODY_TONES))}, preset, 0.06)["b"]
        c["accent"] = palette(rng, {"a": str(rng.choice(ACCENT_TONES))}, preset, 0.06)["a"]
        c["lens"] = palette(rng, {"l": str(rng.choice(LENS_TONES))}, preset, 0.06)["l"]
    if preset == "hard" and p["guards"]:
        c["dark"] = c["arm"]
    elif not (preset == "hard" and p["cam_on"] and chance(rng, 0.65)):
        c["lens"] = c["accent"]
    used = ["body", "canopy", "arm", "accent", "dark", "rotor"] + (["lens"] if p["cam_on"] else [])
    ensure_palette(c, used, (("lens", "accent"), ("rotor", "arm"), ("dark", "arm"), ("canopy", "accent")))
    if preset == "hard" and p["cam_on"] and chance(rng, 0.7):
        if distinct(c, used) >= 6:
            c["dark"] = c["arm"]
        unique_colour(c, "lens", used, BASE["lens"])
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    S = p["S"]
    n_arms = p["n_arms"]
    R_rotor = snap(0.35 * S, 0.005)
    diag = float(np.linalg.norm([S, S, 0.35 * S]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])

    # Central body
    br = snap(max(p["body_r"] * S, 0.08 * S), 0.005)
    if p["body_shape"] == "box":
        bw = snap(1.75 * br, 0.005)
        bd = snap(bw * p["body_aspect"], 0.005)
        body_corner_r = float(np.hypot(0.5 * bw, 0.5 * bd))
    else:
        bw = snap(2.0 * br, 0.005)
        bd = bw
        body_corner_r = br
    bh = snap(max(p["body_h"] * S, 4.0 * f), 0.005)
    h_skid = snap(max(p["skid_h"] * S, 6.0 * f), 0.005)
    d_rail = snap(max(0.025 * S, 2.8 * f), 0.002)
    z_body = d_rail * 0.5 + h_skid

    b_seg = lv["body_seg"]
    if p["body_shape"] == "cyl":
        bprim = {"type": "cyl", "segments": b_seg, "size": [bw, bw, bh]}
        body_ap = apothem(br, b_seg)
    else:
        bprim = {"type": "box", "size": [bw, bd, bh]}
        body_ap = min(br, bd / 2.0)

    bdet = bevel_op("top_ring", max(f, 0.14 * bh), bh, f, 1) if lv["bevel"] else []
    bp.add(PartSpec("body", "hull", None, "body", bprim, attach="ground_on_skids", details=bdet,
                    world=T(0, 0, z_body)))

    # Canopy on top of body
    cw = snap(0.62 * bw, 0.005)
    cd = snap(0.62 * (bw if p["body_shape"] == "cyl" else bd), 0.005)
    ch = snap(max(0.45 * bh, 2.5 * f), 0.005)
    can_prim = {"type": "cyl", "segments": b_seg, "size": [cw, cw, ch]} if p["body_shape"] == "cyl" \
        else {"type": "box", "size": [cw, cd, ch]}
    cdet = [("taper", {"axis": "z", "factor": 0.65})]
    if lv["bevel"]:
        cdet += bevel_op("top_ring", max(f, 0.18 * ch), ch, f, 1)
    bp.add(PartSpec("canopy", "canopy", "body", "canopy", can_prim, attach="top_face", details=cdet,
                    world=T(0, 0, z_body + bh)))

    # Radial arms (x-layout for 4, symmetric for 6/8)
    arm_offset = 180.0 / n_arms
    rot_w = R(0, 0, arm_offset)
    arm_w = snap(max(p["arm_w"] * S, 2.5 * f), 0.002)
    arm_h = snap(max(p["arm_h"] * S, 2.5 * f), 0.002)
    arm_h = min(arm_h, snap(0.65 * bh, 0.002))
    z_arm = z_body + 0.5 * bh - 0.5 * arm_h

    # Ensure radial copies of arms never touch each other inside body
    r_in_min = (0.5 * arm_w + max(0.01 * S, 2.0 * f)) / np.sin(np.pi / n_arms)
    r_in = max(r_in_min, 0.45 * body_ap)
    r_in = min(r_in, body_ap - max(0.015 * S, 2.5 * f))
    r_in = snap(r_in, 0.002)

    # Motor pod sizing and clearance (avoid coplanar Z planes with body / canopy)
    gap_z = max(0.006, 1.5 * f)
    thin_t = snap(max(p["thin_scale"] * S, 1.35 * f), 0.001)
    if 0.017 * diag > 1.35 * f:
        thin_t = min(thin_t, snap(0.016 * diag, 0.001))

    d_mot = snap(max(1.55 * arm_w, 0.068 * S, 3.0 * f), 0.002)
    h_mot = snap(max(1.85 * arm_h, 0.055 * S, 4.0 * f, thin_t + 4.0 * gap_z), 0.002)
    z_mot = z_arm + 0.5 * arm_h - 0.5 * h_mot
    over_body = lv["hubs"] and not p["guards"]  # open rotors clear the body top; guarded ones stay in their ring
    in_ring = lv["hubs"] and p["guards"]
    if in_ring:  # the motor hangs below the arm, so its blades turn just above the arm, inside a flat ring
        z_mot = z_arm + arm_h + gap_z - h_mot
    if over_body:
        min_top = z_body + bh + gap_z
        if z_mot + h_mot < min_top:
            h_mot = snap(min_top - z_mot, 0.002)
    d_hub = snap(max(0.55 * d_mot, 2.5 * f), 0.002)
    h_hub = snap(max(0.45 * h_mot, 3.0 * f, 2.8 * thin_t + gap_z), 0.002)
    z_planes = [z_body, z_body + bh, z_body + bh + ch]
    for _ in range(0 if in_ring else 30):
        z_hub_try = z_mot + h_mot
        zb_try = (z_hub_try + 0.22 * h_hub) if lv["hubs"] else (z_mot + 0.5 * h_mot - 0.5 * thin_t)
        bad_mot = any(abs((z_mot + h_mot) - zp) < gap_z or abs(z_mot - zp) < gap_z for zp in z_planes)
        bad_bld = lv["hubs"] and any(abs(zb_try - zp) < gap_z or abs((zb_try + thin_t) - zp) < gap_z for zp in z_planes)
        if bad_mot or bad_bld:
            h_mot = snap(h_mot + gap_z, 0.002)
            z_mot = z_arm + 0.5 * arm_h - 0.5 * h_mot
            if over_body and z_mot + h_mot < z_body + bh + gap_z:
                h_mot = snap(z_body + bh + gap_z - z_mot, 0.002)
        else:
            break
    z_planes = z_planes + [z_mot, z_mot + h_mot]

    arm_len = snap(R_rotor - r_in, 0.002)
    arm_cuts = lv["arm_cuts"]
    while arm_cuts > 0 and arm_len / (arm_cuts + 1) < 2.5 * f:
        arm_cuts -= 1

    radial = [{"mode": "radial", "count": n_arms, "axis": "z", "angle": 360}]
    if p["arm_style"] == "cyl":
        arm_seg = 4 if (budget == "tiny" and lv["mot_seg"] <= 6) else (6 if lv["mot_seg"] < 12 else 8)
        aprim = {"type": "cyl", "segments": arm_seg, "size": [arm_h, arm_w, arm_len]}
        arm_pre = T(r_in, 0, z_arm + 0.5 * arm_h) @ R(0, 90, 0)
        adet = cuts("x", arm_cuts)
    else:
        aprim = {"type": "box", "size": [arm_len, arm_w, arm_h]}
        arm_pre = T(r_in + 0.5 * arm_len, 0, z_arm)
        adet = cuts("x", arm_cuts)
    bp.add(PartSpec("arms", "arm", "body", "arm", aprim, attach="side_sunk", pre=arm_pre,
                    details=adet, arrays=list(radial), world=rot_w))

    mdet = bevel_op("top_ring", max(f, 0.1 * d_mot), d_mot, f, 1) if lv["bevel"] and lv["mot_seg"] >= 6 else []
    bp.add(PartSpec("motors", "motor", "arms", "dark",
                    {"type": "cyl", "segments": lv["mot_seg"], "size": [d_mot, d_mot, h_mot]},
                    attach="arm_tip", pre=T(R_rotor, 0, z_mot), details=mdet,
                    arrays=list(radial), world=rot_w))

    # Rotor hubs stacked on motors (omitted at lowest LOD to stay under tiny 500-tri cap with guards)
    z_hub = z_mot + h_mot
    if lv["hubs"]:
        bp.add(PartSpec("rotor_hubs", "hub", "motors", "accent",
                        {"type": "cone", "segments": lv["mot_seg"], "size": [d_hub, d_hub, h_hub]},
                        attach="top_face", pre=T(R_rotor, 0, z_hub), arrays=list(radial), world=rot_w))
        blade_parent = "rotor_hubs"
        z_blade = z_hub + 0.22 * h_hub
    else:
        blade_parent = "motors"
        z_blade = z_mot + 0.5 * h_mot - 0.5 * thin_t
        for sgn in (1.0, -1.0):
            cand = z_blade
            ok = False
            for _ in range(10):
                if cand > z_mot + 0.5 * gap_z and cand + thin_t < z_mot + h_mot - 0.5 * gap_z and not any(
                    abs(cand - zp) < gap_z or abs((cand + thin_t) - zp) < gap_z for zp in z_planes
                ):
                    ok = True
                    break
                cand += sgn * 0.5 * gap_z
            if ok:
                z_blade = cand
                break

    # Rotor guard and blade sizing (guarantee no copy overlap and clear body corner radius)
    max_r_out = R_rotor * np.sin(np.pi / n_arms) - max(0.016 * S, 3.0 * f)
    max_r_body = R_rotor - (body_corner_r + max(0.015 * S, 2.5 * f))
    r_lim = min(max_r_out, max_r_body)

    b_seg_use = max(6, lv["blade_seg"])
    if p["blade_style"] == "disc":
        eff_r = np.sqrt(2.0) if b_seg_use == 4 else (1.15 if b_seg_use == 6 else 1.02)
    else:
        eff_r = 1.06
    max_d_rot = snap(2.0 * max_r_out / eff_r, 0.002)

    if p["guards"]:
        d_guard = snap(min(0.36 * S, 2.0 * r_lim), 0.005)
        # The ring holds the arm tip and goes up past the blades, so it really guards them
        base_hg = max(1.8 * arm_h, 0.036 * S, 3.5 * f)
        z_low = z_arm + 0.5 * arm_h - 0.5 * base_hg
        z_top = max(z_low + base_hg, z_blade + thin_t + gap_z)
        g_planes = z_planes + [z_blade, z_blade + thin_t]

        def clear_of(z, step):
            for _ in range(12):
                if all(abs(z - zp) >= gap_z for zp in g_planes):
                    break
                z += step
            return z

        z_guard = round(clear_of(z_low, -0.5 * gap_z), 4)
        h_guard = snap(clear_of(z_top, 0.5 * gap_z) - z_guard, 0.001)
        g_prim = {
            "type": "torus",
            "segments": lv["guard_seg"],
            "minor_segments": lv["guard_min"],
            "thickness": torus_thickness(0.82),
            "size": [d_guard, d_guard, h_guard],
        }
        r_in_g, _, _, flat_g = torus_radii(g_prim)
        d_rot = snap(2.0 * (r_in_g * flat_g - max(0.012 * S, 2.0 * f)) / eff_r, 0.002)
        d_rot = min(max(d_rot, snap(1.5 * d_mot, 0.002)), max_d_rot)
        bp.add(PartSpec("guards", "rotor_guard", "arms", "accent", g_prim, attach="around_arm_tip",
                        pre=T(R_rotor, 0, z_guard), arrays=list(radial), world=rot_w))
    else:
        d_rot = min(snap(0.34 * S, 0.005), max_d_rot)

    if p["blade_style"] == "disc":
        b_prim = {"type": "cyl", "segments": b_seg_use, "size": [d_rot, d_rot, thin_t]}
    else:
        chord = snap(max(0.14 * d_rot, 2.5 * f), 0.002)
        b_prim = {"type": "box", "size": [chord, d_rot, thin_t]}
    bp.add(PartSpec("blades", "rotor_blade", blade_parent, "rotor", b_prim, attach="around_hub",
                    pre=T(R_rotor, 0, z_blade), arrays=list(radial), world=rot_w))

    # Landing skids: 4 vertical struts -> 2 horizontal skid rails along Y (closed side loops = open_frame)
    w_strut = snap(max(0.018 * S, 2.2 * f), 0.002)
    if p["body_shape"] == "cyl":
        lim = max(0.02 * S, (body_ap - max(0.012 * S, 2.0 * f)) / np.sqrt(2.0) - 0.5 * w_strut)
        x_skid = snap(min(0.42 * bw, lim), 0.002)
        y_strut = snap(min(0.42 * bd, lim), 0.002)
    else:
        x_skid = snap(min(0.38 * bw, 0.5 * bw - 0.5 * w_strut - max(0.012 * S, 2.0 * f)), 0.002)
        y_strut = snap(min(0.38 * bd, 0.5 * bd - 0.5 * w_strut - max(0.012 * S, 2.0 * f)), 0.002)
    x_skid = max(x_skid, snap(0.5 * w_strut + max(0.01 * S, 1.5 * f), 0.002))
    y_strut = max(y_strut, snap(0.5 * w_strut + max(0.01 * S, 1.5 * f), 0.002))
    sink_body = max(0.25 * bh, 2.0 * f)
    h_strut = snap(z_body + sink_body - 0.35 * d_rail, 0.002)
    bp.add(PartSpec("skid_struts", "skid_strut", "body", "dark",
                    {"type": "box", "size": [w_strut, w_strut, h_strut]},
                    attach="under_body", pre=T(x_skid, y_strut, 0.35 * d_rail),
                    mirror_ops=["x", "y"], world=np.eye(4)))

    d_rail = max(d_rail, snap(1.35 * w_strut + 0.004, 0.002))
    L_skid = snap(max(2.0 * y_strut + 0.16 * S, 1.35 * bd), 0.005)
    rdet = bevel_op("all", max(f, 0.18 * d_rail), d_rail, f, 1) if lv["bevel"] else []
    bp.add(PartSpec("skid_rails", "skid_rail", "skid_struts", "arm",
                    {"type": "box", "size": [d_rail, L_skid, d_rail]},
                    attach="foot_rail", pre=T(x_skid, 0, 0), details=rdet, mirror_ops=["x"],
                    world=np.eye(4)))

    # Camera pod under belly (hierarchy + small colour; cam_mount well exposed)
    if p["cam_on"]:
        clear_h = max(z_body - d_rail - max(0.015 * S, 2.0 * f), 5.0 * f)
        h_cm = snap(max(0.36 * clear_h, 0.04 * S, 3.0 * f), 0.002)
        w_cm = snap(max(0.028 * S, 2.2 * f), 0.002)
        sink_cm = min(0.16 * h_cm, 0.16 * bh)
        z_cm = z_body + sink_cm - h_cm
        y_cam = -0.14 * bd if p["body_shape"] == "box" else 0.0
        bp.add(PartSpec("cam_mount", "mount", "body", "dark",
                        {"type": "box", "size": [w_cm, w_cm, h_cm]},
                        attach="belly_sunk", world=T(0, y_cam, z_cm)))

        d_cam = snap(max(0.062 * S, 1.7 * w_cm, 3.5 * f), 0.002)
        h_cam = snap(min(0.45 * clear_h, max(0.048 * S, 3.5 * f)), 0.002)
        z_cam = z_cm - h_cam
        bp.add(PartSpec("cam_body", "camera", "cam_mount", "dark",
                        {"type": "box", "size": [d_cam, d_cam, h_cam]},
                        attach="under_mount", world=T(0, y_cam, z_cam)))

        d_lens = snap(min(0.62 * min(d_cam, h_cam), max(0.025 * S, 2.5 * f)), 0.002)
        l_lens = snap(max(0.03 * S, 2.5 * f), 0.002)
        bp.add(PartSpec("cam_lens", "lens", "cam_body", "lens",
                        {"type": "cyl", "segments": max(6, lv["mot_seg"]) if lv["hubs"] else 4, "size": [d_lens, d_lens, l_lens]},
                        attach="front_sunk",
                        world=T(0, y_cam - 0.5 * d_cam + 0.3 * l_lens, z_cam + 0.5 * h_cam) @ R(90, 0, 0)))

    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
