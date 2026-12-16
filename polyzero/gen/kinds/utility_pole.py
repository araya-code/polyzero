"""utility_pole (buildings_structures): tapering wood or metal utility pole with 1-3 crossarms,
diagonal braces, rows of ceramic insulators, short cable stubs, optional transformer can and
streetlight arm; 6-12 m tall.

Tree: [base_collar ->] pole -> crossarms -> braces; crossarms -> insulators -> cable_stubs;
      pole -> [tx_bracket -> transformer]; pole -> [street_arm -> lamp_head -> lamp_lens].
Contact & flush: pole sits on z=0 (or base_collar); crossarms overlap pole; braces connect pole
to crossarm ends; insulators stack on crossarms; cable stubs sink into insulators.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, T, chance, draw, draw_int, feature_floor, snap
from ..parts_buildings_b import (
    bevel_op,
    cuts,
    ensure_distinct_colours,
    min_extent,
    palette,
    rod_pose,
    run_sampler,
)

KIND = "utility_pole"
FAMILY = "buildings_structures"
BUDGETS = ("tiny", "small")
TAGS = ("array", "tilted", "thin", "hierarchy")

BASE = {
    "pole": "#78583C",
    "arm": "#6A4C32",
    "metal": "#6E747C",
    "insulator": "#4E8296",
    "cable": "#25282E",
    "accent": "#E0B448",
}
WOOD_COLS = ("#78583C", "#8C6848", "#5E432C", "#6E5A48")
METAL_COLS = ("#6E747C", "#5A626A", "#828890", "#4E555C")
INS_COLS = ("#4E8296", "#3E7058", "#B8B0A0", "#7E483E")
ACCENT_COLS = ("#E0B448", "#D47A28", "#48A0B8", "#C84838")

LEVELS = [
    {"p_seg": 8, "arm_seg": 4, "ins_seg": 6, "cab_seg": 4, "p_cuts": 0, "bev": 0},
    {"p_seg": 8, "arm_seg": 6, "ins_seg": 6, "cab_seg": 4, "p_cuts": 1, "bev": 1},
    {"p_seg": 10, "arm_seg": 6, "ins_seg": 8, "cab_seg": 6, "p_cuts": 2, "bev": 1},
    {"p_seg": 12, "arm_seg": 8, "ins_seg": 8, "cab_seg": 6, "p_cuts": 3, "bev": 1},
    {"p_seg": 12, "arm_seg": 8, "ins_seg": 10, "cab_seg": 8, "p_cuts": 4, "bev": 2},
    {"p_seg": 14, "arm_seg": 8, "ins_seg": 12, "cab_seg": 8, "p_cuts": 6, "bev": 2},
    {"p_seg": 16, "arm_seg": 10, "ins_seg": 12, "cab_seg": 8, "p_cuts": 8, "bev": 2},
]
START = {"tiny": 0, "small": 3}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    hard = preset == "hard"
    p["H"] = snap(draw(rng, preset, 8.6, 6.2, 11.6), 0.1)
    p["metal_pole"] = False if plain else chance(rng, 0.35)
    p["pole_d"] = snap(draw(rng, preset, 0.34, 0.26, 0.44), 0.01)
    p["taper"] = round(draw(rng, preset, 0.72, 0.64, 0.80), 3)

    p["n_arms"] = 2 if plain else draw_int(rng, preset, 2, 1, 3)
    p["arm_w"] = snap(draw(rng, preset, 2.1, 1.5, 2.8), 0.05)
    p["arm_pitch"] = snap(draw(rng, preset, 0.68, 0.54, 0.86), 0.02)
    p["n_ins"] = 4 if plain else int(rng.choice([4, 6]))

    p["brace"] = True if (plain or hard) else chance(rng, 0.85)
    p["cables"] = True if (plain or hard) else chance(rng, 0.80)
    p["cab_len"] = snap(draw(rng, preset, 0.75, 0.55, 0.95), 0.05)
    p["transformer"] = False if plain else chance(rng, 0.45 if budget == "small" else 0.25)
    p["streetlight"] = False if plain else (True if hard else chance(rng, 0.50))

    c = palette(rng, BASE, preset, 0.08)
    if not plain:
        if p["metal_pole"]:
            c["pole"] = palette(rng, {"p": str(rng.choice(METAL_COLS))}, preset, 0.06)["p"]
            c["arm"] = c["metal"]
        else:
            c["pole"] = palette(rng, {"p": str(rng.choice(WOOD_COLS))}, preset, 0.06)["p"]
            c["arm"] = c["pole"] if chance(rng, 0.4) else c["arm"]
        c["insulator"] = palette(rng, {"i": str(rng.choice(INS_COLS))}, preset, 0.06)["i"]
        c["accent"] = palette(rng, {"a": str(rng.choice(ACCENT_COLS))}, preset, 0.06)["a"]
    used = ["pole", "arm", "insulator"] + (["cable"] if p["cables"] else []) + (["metal"] if p["transformer"] or p["metal_pole"] else []) + (["accent"] if p["streetlight"] else [])
    ensure_distinct_colours(rng, c, used, (("insulator", BASE["insulator"]), ("cable", BASE["cable"]), ("accent", BASE["accent"])),
                            preset, 0.08)
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    H = p["H"]
    pd = p["pole_d"]
    arm_w = p["arm_w"]
    diag = float(np.linalg.norm([arm_w + 0.8, 1.8, H]))
    f = feature_floor(diag)
    m_ext = min_extent(diag, f)

    pd = snap(max(pd, 1.8 * m_ext), 0.01)
    arm_t = snap(max(0.11, 1.4 * m_ext), 0.01)
    brace_d = snap(max(0.055, m_ext), 0.005)
    ins_d = snap(max(0.09, 1.3 * m_ext), 0.005)
    ins_h = snap(max(0.13, 1.6 * m_ext), 0.01)
    cab_d = snap(max(0.05, m_ext), 0.005)

    bp = Blueprint(KIND, budget, p["colours"])

    # 1. Base collar (optional) + Main tapering pole ------------------------------------------------------------
    pole_det = [("taper", {"axis": "z", "factor": p["taper"]})]
    if lv["p_cuts"]:
        pole_det += cuts("z", lv["p_cuts"], 0.15, 0.85)
    bp.add(PartSpec("pole", "pole", None, "pole",
                    {"type": "cyl", "segments": lv["p_seg"], "size": [pd, pd, H]},
                    attach="ground", details=pole_det, world=T(0.0, 0.0, 0.0)))

    if p["metal_pole"]:
        col_d = snap(pd + 0.10, 0.01)
        col_h = snap(0.32, 0.01)
        bp.add(PartSpec("base_collar", "base", "pole", "metal",
                        {"type": "cyl", "segments": lv["p_seg"], "size": [col_d, col_d, col_h]},
                        attach="base_collar", world=T(0.0, 0.0, 0.02)))

    # 2. Crossarms (1-3 in Z) + Diagonal Braces + Insulators + Cable Stubs --------------------------------------
    na = p["n_arms"]
    pitch_z = p["arm_pitch"]
    z_top_arm = snap(H - 0.42, 0.01)
    z_bot_arm = snap(z_top_arm - (na - 1) * pitch_z, 0.01)
    pd_at_arm = pd * (1.0 - (1.0 - p["taper"]) * (z_top_arm / H))
    y_arm = snap(-0.5 * pd_at_arm - 0.35 * arm_t, 0.01)

    arm_det = bevel_op(max(f, 0.10 * arm_t), arm_t, f, edges="all", segments=1) if lv["bev"] else []
    arm_arr = [{"mode": "linear", "count": na, "offset": [0.0, 0.0, round(pitch_z, 4)]}] if na > 1 else []
    bp.add(PartSpec("crossarms", "crossarm", "pole", "arm",
                    {"type": "box", "size": [arm_w, arm_t, arm_t]},
                    attach="pole_crossarms", pre=T(0.0, y_arm, z_bot_arm),
                    details=arm_det, arrays=arm_arr, world=np.eye(4)) if arm_arr else
           PartSpec("crossarms", "crossarm", "pole", "arm",
                    {"type": "box", "size": [arm_w, arm_t, arm_t]},
                    attach="pole_crossarms", details=arm_det,
                    world=T(0.0, y_arm, z_bot_arm)))

    if p["brace"]:
        b_drop = snap(min(0.46 * pitch_z, 0.42), 0.01)
        p_pole = np.array([0.0, y_arm, z_bot_arm + 0.5 * arm_t - b_drop])
        p_arm = np.array([0.36 * arm_w, y_arm, z_bot_arm + 0.5 * arm_t])
        b_pose, b_len = rod_pose(p_pole, p_arm, sink0=0.04, sink1=0.03)
        bp.add(PartSpec("braces", "brace", "crossarms", "metal",
                        {"type": "cyl", "segments": lv["arm_seg"], "size": [brace_d, brace_d, round(b_len, 4)]},
                        attach="crossarm_brace", pre=b_pose, arrays=arm_arr,
                        mirror_ops=["x"], world=np.eye(4)))

    # Insulators in rows on top of crossarms (mirrored in X -> even count 4 or 6)
    n_half = p["n_ins"] // 2
    x_in_min = max(0.5 * pd_at_arm + 0.14, 0.16 * arm_w)
    x_in_max = 0.5 * arm_w - 0.10
    x_step = (x_in_max - x_in_min) / max(n_half - 1, 1)
    z_ins = snap(z_top_arm + arm_t - 0.01, 0.01)
    ins_det = [("taper", {"axis": "z", "factor": 0.78})]
    ins_arr = [{"mode": "linear", "count": n_half, "offset": [round(x_step, 4), 0.0, 0.0]}] if n_half > 1 else []
    bp.add(PartSpec("insulators", "insulator", "crossarms", "insulator",
                    {"type": "cyl", "segments": lv["ins_seg"], "size": [ins_d, ins_d, ins_h]},
                    attach="top_of_crossarm", pre=T(x_in_min, y_arm, z_ins),
                    details=ins_det, arrays=ins_arr, mirror_ops=["x"], world=np.eye(4)))

    if p["cables"]:
        cab_len = p["cab_len"]
        p_c0 = np.array([x_in_min, y_arm, z_ins + 0.72 * ins_h])
        p_c1 = np.array([x_in_min, y_arm - cab_len, z_ins + 0.72 * ins_h - 0.22 * cab_len])
        c_pose, c_len = rod_pose(p_c0, p_c1, sink0=0.02, sink1=0.0)
        bp.add(PartSpec("cable_stubs", "cable", "insulators", "cable",
                        {"type": "cyl", "segments": lv["cab_seg"], "size": [cab_d, cab_d, round(c_len, 4)]},
                        attach="insulator_wires", pre=c_pose, arrays=ins_arr,
                        mirror_ops=["x"], world=np.eye(4)))

    # 3. Optional Transformer Can on +Y side --------------------------------------------------------------------
    if p["transformer"]:
        tx_z = snap(z_bot_arm - 1.05, 0.02)
        tx_d = snap(max(0.42, 1.35 * pd), 0.01)
        tx_h = snap(0.72, 0.02)
        y_tx = snap(0.5 * pd + 0.5 * tx_d + 0.08, 0.01)
        bp.add(PartSpec("tx_bracket", "bracket", "pole", "metal",
                        {"type": "box", "size": [snap(0.45 * pd, 0.01), snap(y_tx, 0.01), snap(0.10, 0.01)]},
                        attach="pole_mount", world=T(0.0, 0.5 * y_tx, tx_z + 0.5 * tx_h)))
        bp.add(PartSpec("transformer", "transformer", "tx_bracket", "metal",
                        {"type": "cyl", "segments": lv["p_seg"], "size": [tx_d, tx_d, tx_h]},
                        attach="transformer_can",
                        details=bevel_op(max(f, 0.04), tx_d, f, edges="top_ring", segments=1) if lv["bev"] else [],
                        world=T(0.0, y_tx, tx_z)))

    # 4. Optional Streetlight Arm + Lamp Head + Accent Lens -----------------------------------------------------
    if p["streetlight"]:
        z_sl = snap(0.68 * H, 0.02)
        sl_reach = snap(1.15, 0.05)
        sl_rise = snap(0.42, 0.02)
        p_s0 = np.array([0.35 * pd, 0.0, z_sl])
        p_s1 = np.array([sl_reach, 0.0, z_sl + sl_rise])
        s_pose, s_len = rod_pose(p_s0, p_s1, sink0=0.06, sink1=0.03)
        bp.add(PartSpec("street_arm", "arm", "pole", "metal",
                        {"type": "cyl", "segments": lv["arm_seg"], "size": [brace_d, brace_d, round(s_len, 4)]},
                        attach="pole_arm", world=s_pose))
        lh_w = snap(max(0.28, 3.0 * m_ext), 0.01)
        lh_d = snap(max(0.18, 2.2 * m_ext), 0.01)
        lh_h = snap(max(0.10, 1.4 * m_ext), 0.01)
        bp.add(PartSpec("lamp_head", "lamp", "street_arm", "metal",
                        {"type": "box", "size": [lh_w, lh_d, lh_h]},
                        attach="arm_tip", world=T(sl_reach + 0.35 * lh_w, 0.0, z_sl + sl_rise - 0.5 * lh_h)))
        bp.add(PartSpec("lamp_lens", "lens", "lamp_head", "accent",
                        {"type": "box", "size": [snap(0.76 * lh_w, 0.01), snap(0.76 * lh_d, 0.01), snap(max(0.05, m_ext), 0.01)]},
                        attach="lamp_bottom", world=T(sl_reach + 0.35 * lh_w, 0.0, z_sl + sl_rise - 0.5 * lh_h - 0.03)))

    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    return run_sampler(lambda _: _params(rng, budget, preset), _blueprint, budget, LEVELS, START[budget], cfg)
