"""oil_derrick (buildings_structures, held-out): tapering 4-leg lattice tower (legs leaning inward 6-12 deg,
X bracing and horizontal girts per level), base pad, elevated platform, crown deck and crown block
with pulley, inclined ladder, and base shed; 10-40 m tall.

Tree: pad -> legs -> girts_k / xbrace_fb_k / xbrace_lr_k; pad -> platform;
      legs -> crown_deck -> crown_frame -> pulley; pad -> ladder_rails -> ladder_rungs;
      pad -> shed -> shed_roof.
Contact & flush: pad sits at z=0; legs sink into pad and crown_deck; girts/braces connect leg
centerlines at each bay; ladder rails run from pad to crown_deck along -Y face; shed sits on pad.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, snap
from ..parts_buildings_b import (
    bevel_op,
    cuts,
    ensure_distinct_colours,
    min_extent,
    palette,
    rod_pose,
    run_sampler,
)

KIND = "oil_derrick"
FAMILY = "buildings_structures"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "thin", "open_frame", "hierarchy")

BASE = {
    "steel": "#6B727A",
    "trim": "#484E56",
    "pad": "#8C8B84",
    "shed": "#5E685C",
    "roof": "#42484E",
    "accent": "#D4882A",
}
STEEL_COLS = ("#6B727A", "#7A5442", "#586470", "#827E74", "#4A525A")
SHED_COLS = ("#5E685C", "#7A5240", "#526274", "#7C7462")
ACCENT_COLS = ("#D4882A", "#C84232", "#D8B038", "#3E7C96")

LEVELS = [
    {"seg": 4, "p_seg": 8, "bev": 0, "shed_cuts": 0},
    {"seg": 6, "p_seg": 8, "bev": 1, "shed_cuts": 1},
    {"seg": 6, "p_seg": 10, "bev": 1, "shed_cuts": 2},
    {"seg": 8, "p_seg": 12, "bev": 1, "shed_cuts": 3},
    {"seg": 10, "p_seg": 14, "bev": 2, "shed_cuts": 4},
    {"seg": 12, "p_seg": 16, "bev": 2, "shed_cuts": 6},
    {"seg": 14, "p_seg": 16, "bev": 2, "shed_cuts": 10},
    {"seg": 16, "p_seg": 16, "bev": 2, "shed_cuts": 14},
]
START = {"small": 1, "medium": 5}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    hard = preset == "hard"
    p["H"] = snap(draw(rng, preset, 18.0, 11.0, 32.0), 0.1)
    p["lean_deg"] = draw(rng, preset, 8.0, 5.8, 11.5)
    p["r_top"] = snap(draw(rng, preset, 0.78, 0.58, 1.15), 0.01)
    p["n_bays"] = 3 if (budget == "small") else (5 if plain else draw_int(rng, preset, 5, 4, 6))
    p["h_pad"] = snap(draw(rng, preset, 0.45, 0.30, 0.65), 0.01)
    p["platform"] = True if (plain or hard) else chance(rng, 0.85)
    p["shed_side"] = 1 if plain else int(rng.choice([-1, 1]))

    c = palette(rng, BASE, preset, 0.08)
    if not plain:
        c["steel"] = palette(rng, {"s": str(rng.choice(STEEL_COLS))}, preset, 0.06)["s"]
        c["shed"] = palette(rng, {"h": str(rng.choice(SHED_COLS))}, preset, 0.06)["h"]
        c["accent"] = palette(rng, {"a": str(rng.choice(ACCENT_COLS))}, preset, 0.06)["a"]
    used = ["steel", "trim", "pad", "shed", "roof", "accent"]
    ensure_distinct_colours(rng, c, used, (("pad", BASE["pad"]), ("shed", BASE["shed"]), ("accent", BASE["accent"])),
                            preset, 0.08)
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    H = p["H"]
    h_pad = p["h_pad"]
    r_top = p["r_top"]
    r_bot = snap(r_top + (H - h_pad) * float(np.tan(np.radians(p["lean_deg"]))), 0.01)
    shed_w = snap(max(1.4, min(2.4, 0.65 * r_bot)), 0.05)
    shed_d = snap(max(1.4, min(2.4, 0.65 * r_bot)), 0.05)
    shed_h = snap(max(1.6, min(2.6, 0.14 * H)), 0.05)

    diag = float(np.linalg.norm([2.0 * r_bot + shed_w + 1.0, 2.0 * r_bot + 1.0, H + 1.5]))
    f = feature_floor(diag)
    m_ext = min_extent(diag, f)

    leg_d = snap(max(0.18, 0.015 * H, 1.3 * m_ext), 0.01)
    brace_d = snap(max(0.11, 0.009 * H, 1.05 * m_ext), 0.01)
    girt_d = snap(max(0.12, 0.010 * H, 1.08 * m_ext), 0.01)
    lad_d = snap(max(0.08, 1.02 * m_ext), 0.01)

    bp = Blueprint(KIND, budget, p["colours"])

    # 1. Base Pad (widened on shed_side to seat the base shed) ------------------------------------------------
    pad_half = snap(r_bot + 0.55, 0.05)
    pad_x_ext = snap(shed_w + 0.45, 0.05)
    pad_w = snap(2.0 * pad_half + pad_x_ext, 0.05)
    pad_d = snap(2.0 * pad_half, 0.05)
    pad_cx = snap(p["shed_side"] * 0.5 * pad_x_ext, 0.05)
    pad_det = bevel_op(max(f, 0.14 * h_pad), h_pad, f, edges="top_ring", segments=lv["bev"]) if lv["bev"] else []
    bp.add(PartSpec("pad", "pad", None, "pad",
                    {"type": "box", "size": [pad_w, pad_d, h_pad]},
                    attach="ground", details=pad_det, world=T(pad_cx, 0.0, 0.0)))

    # 2. Four Leaning Legs (mirror_ops=["x", "y"]) ---------------------------------------------------------------
    p_leg0 = np.array([r_bot, r_bot, h_pad])
    p_leg1 = np.array([r_top, r_top, H])
    leg_pose, leg_len = rod_pose(p_leg0, p_leg1, sink0=0.04, sink1=0.04)
    bp.add(PartSpec("legs", "leg", "pad", "steel",
                    {"type": "box", "size": [leg_d, leg_d, round(leg_len, 4)]},
                    attach="tower_legs", pre=leg_pose, mirror_ops=["x", "y"], world=np.eye(4)))

    # 3. Horizontal Girts + X-Bracing per bay --------------------------------------------------------------------
    nb = p["n_bays"]
    z_levels = np.linspace(h_pad, H, nb + 1)
    r_levels = np.linspace(r_bot, r_top, nb + 1)
    for k in range(nb):
        z0, z1 = float(z_levels[k]), float(z_levels[k + 1])
        r0, r1 = float(r_levels[k]), float(r_levels[k + 1])
        # X-brace on front/back (+/-Y) faces: one diagonal mirrored in x & y gives all 4 struts
        p_fb0 = np.array([-r0, r0, z0])
        p_fb1 = np.array([r1, r1, z1])
        fb_pose, fb_len = rod_pose(p_fb0, p_fb1, sink0=0.02, sink1=0.02)
        bp.add(PartSpec(f"xbrace_fb_{k}", "brace", "legs", "steel",
                        {"type": "cyl", "segments": lv["seg"], "size": [brace_d, brace_d, round(fb_len, 4)]},
                        attach="bay_brace", pre=fb_pose, mirror_ops=["x", "y"], world=np.eye(4)))
        # X-brace on left/right (+/-X) faces
        p_lr0 = np.array([r0, -r0, z0])
        p_lr1 = np.array([r1, r1, z1])
        lr_pose, lr_len = rod_pose(p_lr0, p_lr1, sink0=0.02, sink1=0.02)
        bp.add(PartSpec(f"xbrace_lr_{k}", "brace", "legs", "steel",
                        {"type": "cyl", "segments": lv["seg"], "size": [brace_d, brace_d, round(lr_len, 4)]},
                        attach="bay_brace", pre=lr_pose, mirror_ops=["x", "y"], world=np.eye(4)))
        if k > 0 and not (k == 1 and p["platform"]):
            # Horizontal girt ring at z0
            g_fb_pose, g_fb_len = rod_pose(np.array([-r0, r0, z0]), np.array([r0, r0, z0]), sink0=0.02, sink1=0.02)
            bp.add(PartSpec(f"girt_fb_{k}", "girt", "legs", "trim",
                            {"type": "box", "size": [girt_d, girt_d, round(g_fb_len, 4)]},
                            attach="bay_girt", pre=g_fb_pose, mirror_ops=["y"], world=np.eye(4)))
            g_lr_pose, g_lr_len = rod_pose(np.array([r0, -r0, z0]), np.array([r0, r0, z0]), sink0=0.0, sink1=0.0)
            bp.add(PartSpec(f"girt_lr_{k}", "girt", "legs", "trim",
                            {"type": "box", "size": [snap(girt_d + 0.04, 0.01), snap(girt_d + 0.04, 0.01), round(g_lr_len, 4)]},
                            attach="bay_girt", pre=g_lr_pose, mirror_ops=["x"], world=np.eye(4)))

    # 4. Optional Elevated Work Platform -------------------------------------------------------------------------
    if p["platform"]:
        z_plat = float(z_levels[1])
        r_plat = snap(float(r_levels[1]) + 0.18, 0.05)
        h_plat = snap(max(0.18, m_ext), 0.02)
        bp.add(PartSpec("platform", "platform", "legs", "trim",
                        {"type": "box", "size": [2.0 * r_plat, 2.0 * r_plat, h_plat]},
                        attach="mid_platform", world=T(0.0, 0.0, z_plat - 0.5 * h_plat)))

    # 5. Crown Deck + Crown Block + Pulley Wheel -----------------------------------------------------------------
    cw = snap(2.0 * r_top + 0.50, 0.05)
    ch = snap(max(0.22, 1.2 * m_ext), 0.02)
    bp.add(PartSpec("crown_deck", "deck", "legs", "trim",
                    {"type": "box", "size": [cw, cw, ch]},
                    attach="tower_top", world=T(0.0, 0.0, H - 0.04)))
    z_deck = H - 0.04 + ch
    cb_w = snap(max(0.24, 1.4 * leg_d), 0.02)
    cb_h = snap(max(0.75, 0.045 * H), 0.05)
    bp.add(PartSpec("crown_posts", "crown", "crown_deck", "steel",
                    {"type": "box", "size": [cb_w, cb_w, cb_h]},
                    attach="crown_frame", pre=T(0.55 * r_top, 0.0, z_deck),
                    mirror_ops=["x"], world=np.eye(4)))
    bp.add(PartSpec("crown_beam", "crown", "crown_posts", "trim",
                    {"type": "box", "size": [snap(1.1 * r_top + cb_w + 0.16, 0.02), snap(cb_w + 0.08, 0.02), cb_w]},
                    attach="crown_top", world=T(0.0, 0.0, z_deck + cb_h)))
    pul_d = snap(max(0.42, 0.70 * cb_h), 0.02)
    pul_t = snap(max(0.14, 1.1 * m_ext), 0.02)
    bp.add(PartSpec("pulley", "pulley", "crown_beam", "accent",
                    {"type": "cyl", "segments": lv["p_seg"], "size": [pul_d, pul_d, pul_t]},
                    attach="pulley_wheel",
                    world=T(0.0, 0.5 * pul_t, z_deck + cb_h - 0.45 * pul_d) @ R(90.0, 0.0, 0.0)))

    # 6. Inclined Ladder along -Y face (clears platform edge and seats on pad & crown_deck) -------------------------
    lad_w = snap(max(0.45, 0.55 * r_top), 0.02)
    off_y_bot = 0.46
    off_y_top = 0.20
    p_l0 = np.array([0.5 * lad_w, -r_bot - off_y_bot, h_pad])
    p_l1 = np.array([0.5 * lad_w, -r_top - off_y_top, H])
    l_pose, l_len = rod_pose(p_l0, p_l1, sink0=0.04, sink1=0.04)
    bp.add(PartSpec("ladder_rails", "ladder", "pad", "accent",
                    {"type": "cyl", "segments": 6, "size": [lad_d, lad_d, round(l_len, 4)]},
                    attach="side_ladder", pre=l_pose, mirror_ops=["x"], world=np.eye(4)))

    n_rungs = max(6, int(round((H - h_pad) / 1.4)))
    rung_d = snap(max(0.07, m_ext), 0.01)
    rung_step = (p_l1 - p_l0) / (n_rungs + 1)
    p_r0 = np.array([-0.5 * lad_w, -r_bot - off_y_bot, h_pad]) + rung_step
    p_r1 = np.array([0.5 * lad_w, -r_bot - off_y_bot, h_pad]) + rung_step
    r_pose, r_len = rod_pose(p_r0, p_r1, sink0=0.01, sink1=0.01)
    bp.add(PartSpec("ladder_rungs", "ladder", "ladder_rails", "trim",
                    {"type": "cyl", "segments": 6, "size": [rung_d, rung_d, round(r_len, 4)]},
                    attach="ladder_steps", pre=r_pose,
                    arrays=[{"mode": "linear", "count": n_rungs,
                             "offset": [0.0, round(float(rung_step[1]), 4), round(float(rung_step[2]), 4)]}],
                    world=np.eye(4)))

    # 7. Base Shed on widened Pad --------------------------------------------------------------------------------
    x_shed = snap(p["shed_side"] * (r_bot + 0.5 * shed_w + 0.25), 0.05)
    w_ins = round(max(f, 0.14 * min(shed_w, shed_h)), 4)
    s_det = [("inset", {"faces": "side_-y", "width": w_ins})]
    bp.add(PartSpec("shed", "shed", "pad", "shed",
                    {"type": "box", "size": [shed_w, shed_d, shed_h]},
                    attach="base_shed", details=s_det, world=T(x_shed, 0.0, h_pad)))
    bp.add(PartSpec("shed_roof", "roof", "shed", "roof",
                    {"type": "box", "size": [snap(shed_w + 0.20, 0.02), snap(shed_d + 0.20, 0.02), snap(max(0.18, m_ext), 0.02)]},
                    attach="stack_on_shed", world=T(x_shed, 0.0, h_pad + shed_h)))

    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    return run_sampler(lambda _: _params(rng, budget, preset), _blueprint, budget, LEVELS, START[budget], cfg)
