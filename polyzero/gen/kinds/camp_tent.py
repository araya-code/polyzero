"""camp_tent (buildings_structures): ridge tent (wedge body) or bell tent (cone on low wall), entrance flap,
poles, guy ropes slanting 35-55 deg to ground pegs; 2-5 m long.

Tree: groundsheet -> body [-> bell_roof] -> ridge_pole / center_pole -> finial;
      body -> front_poles -> doorway -> flaps;
      body -> guy_ropes -> pegs.
Contact & flush: groundsheet sits at z=0; body sits on groundsheet; guy ropes sink into body and pegs;
pegs sit on z=0.0; no two parts share coplanar same-normal faces.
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

KIND = "camp_tent"
FAMILY = "buildings_structures"
BUDGETS = ("tiny", "small")
TAGS = ("tilted", "thin", "hierarchy")

BASE = {
    "canvas": "#C8A97E",
    "trim": "#4A5A42",
    "ground": "#3A3E36",
    "wood": "#7A5234",
    "rope": "#D8CBB0",
    "accent": "#C85A32",
}
CANVAS_COLS = ("#C8A97E", "#6B7B58", "#B56A45", "#8B958C", "#D6C6A8", "#5A6B7A")
TRIM_COLS = ("#4A5A42", "#3B4A54", "#6E4730", "#3D3A36")
ACCENT_COLS = ("#C85A32", "#D49B35", "#3A6B8C", "#A83838")

LEVELS = [
    {"seg": 6, "bell_seg": 8, "rope_seg": 4, "bev": 0, "cuts": 0},
    {"seg": 6, "bell_seg": 10, "rope_seg": 6, "bev": 1, "cuts": 1},
    {"seg": 8, "bell_seg": 12, "rope_seg": 6, "bev": 1, "cuts": 2},
    {"seg": 10, "bell_seg": 12, "rope_seg": 8, "bev": 1, "cuts": 3},
    {"seg": 12, "bell_seg": 14, "rope_seg": 8, "bev": 2, "cuts": 4},
    {"seg": 12, "bell_seg": 16, "rope_seg": 10, "bev": 2, "cuts": 6},
    {"seg": 14, "bell_seg": 16, "rope_seg": 12, "bev": 2, "cuts": 8},
    {"seg": 16, "bell_seg": 16, "rope_seg": 14, "bev": 2, "cuts": 10},
]
START = {"tiny": 0, "small": 4}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    hard = preset == "hard"
    p["style"] = "ridge" if chance(rng, 0.55) else "bell"
    p["L"] = snap(draw(rng, preset, 3.2, 2.2, 4.6), 0.05)
    p["W"] = snap(draw(rng, preset, 2.2, 1.6, 3.0), 0.05)
    p["H"] = snap(draw(rng, preset, 1.65, 1.25, 2.25), 0.05)
    p["h_base"] = snap(draw(rng, preset, 0.05, 0.04, 0.07), 0.01)
    p["h_wall"] = snap(draw(rng, preset, 0.45, 0.32, 0.62), 0.02)
    p["door_w_frac"] = draw(rng, preset, 0.56, 0.50, 0.64)
    p["door_h_frac"] = draw(rng, preset, 0.72, 0.65, 0.78)

    p["n_ropes"] = draw_int(rng, preset, 3, 2, 4)
    p["rope_deg"] = draw(rng, preset, 45.0, 36.0, 54.0)
    p["rope_d"] = snap(draw(rng, preset, 0.028, 0.024, 0.036) * (0.85 if hard else 1.0), 0.002, low=0.022)
    p["pole_d"] = snap(draw(rng, preset, 0.055, 0.042, 0.075), 0.005)
    p["flaps"] = True if hard else chance(rng, 0.75)

    c = palette(rng, BASE, preset, 0.08)
    if not plain:
        c["canvas"] = palette(rng, {"c": str(rng.choice(CANVAS_COLS))}, preset, 0.06)["c"]
        c["trim"] = palette(rng, {"t": str(rng.choice(TRIM_COLS))}, preset, 0.06)["t"]
        c["accent"] = palette(rng, {"a": str(rng.choice(ACCENT_COLS))}, preset, 0.06)["a"]
    used = ["canvas", "trim", "ground", "wood", "rope", "accent"]
    ensure_distinct_colours(rng, c, used, (("trim", BASE["trim"]), ("accent", BASE["accent"]), ("wood", BASE["wood"])),
                            preset, 0.08)
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    L, W, H = p["L"], p["W"], p["H"]
    hb = p["h_base"]
    diag = float(np.linalg.norm([W + 1.2, L + 0.6, H + 0.3]))
    f = feature_floor(diag)
    m_ext = min_extent(diag, f)

    rope_d = snap(max(p["rope_d"], m_ext), 0.002)
    pole_d = snap(max(p["pole_d"], 1.3 * m_ext), 0.005)
    peg_d = snap(max(1.4 * rope_d, m_ext), 0.002)
    peg_h = snap(max(0.14, 3.0 * rope_d), 0.01)

    bp = Blueprint(KIND, budget, p["colours"])

    if p["style"] == "ridge":
        # 1. Groundsheet + Wedge tent body (two mirrored halves meeting back-to-back at x=0)
        gs_det = bevel_op(max(f, 0.15 * hb), hb, f, edges="top_ring", segments=1) if lv["bev"] else []
        bp.add(PartSpec("groundsheet", "base", None, "ground",
                        {"type": "box", "size": [snap(W + 0.12, 0.01), snap(L + 0.12, 0.01), hb]},
                        attach="ground", details=gs_det, world=T(0.0, 0.0, 0.0)))

        # Wedge local: y=+0.5 is vertical face; R(0,0,90) puts vertical face at x=0, slope going to +x
        b_det = cuts("y", lv["cuts"], 0.15, 0.85) if lv["cuts"] else []
        bp.add(PartSpec("tent_body", "tent", "groundsheet", "canvas",
                        {"type": "wedge", "size": [L, snap(0.5 * W, 0.01), H]},
                        attach="stack_on_base", pre=T(0.25 * W, 0.0, 0.0) @ R(0.0, 0.0, 90.0), details=b_det,
                        mirror_ops=["x"], world=T(0.0, 0.0, hb)))

        # 2. Ridge pole + front/back upright poles + finials
        z_ridge = hb + H
        y_pole = snap(0.5 * L + 0.06 + 0.5 * pole_d + 0.02, 0.01)
        rp_len = snap(2.0 * y_pole + pole_d + 0.04, 0.01)
        bp.add(PartSpec("ridge_pole", "pole", "tent_body", "wood",
                        {"type": "cyl", "segments": lv["seg"], "size": [pole_d, pole_d, rp_len]},
                        attach="ridge_top",
                        world=T(0.0, 0.5 * rp_len, z_ridge - 0.35 * pole_d) @ R(90.0, 0.0, 0.0)))

        up_d = snap(pole_d + 0.014, 0.002)
        h_pole = snap(z_ridge + 0.05, 0.01)
        bp.add(PartSpec("upright_poles", "pole", "ridge_pole", "wood",
                        {"type": "cyl", "segments": lv["seg"], "size": [up_d, up_d, h_pole]},
                        attach="ground_to_ridge", pre=T(0.0, y_pole, 0.0),
                        mirror_ops=["y"], world=np.eye(4)))

        fin_d = snap(max(1.5 * up_d, 0.08), 0.005)
        bp.add(PartSpec("pole_caps", "finial", "upright_poles", "accent",
                        {"type": "cone", "segments": lv["seg"], "size": [fin_d, fin_d, fin_d]},
                        attach="cap_top", pre=T(0.0, y_pole, h_pole - 0.01),
                        mirror_ops=["y"], world=np.eye(4)))

        # 3. Triangular entrance opening + optional folded-back flaps inside the -Y front triangle
        dw_w = snap(p["door_w_frac"] * W, 0.01)
        dw_h = snap(p["door_h_frac"] * H, 0.01)
        z_door = snap(hb + 0.02, 0.01)
        bp.add(PartSpec("doorway", "door", "tent_body", "trim",
                        {"type": "wedge", "size": [0.05, snap(0.5 * dw_w, 0.01), dw_h]},
                        attach="front_opening", pre=T(0.25 * dw_w, 0.0, 0.0) @ R(0.0, 0.0, 90.0),
                        mirror_ops=["x"], world=T(0.0, -0.5 * L - 0.005, z_door)))
        if p["flaps"]:
            fl_w = snap(max(m_ext, 0.065 * W), 0.01)
            theta = float(np.arctan2(0.5 * dw_w, dw_h))
            edge_len = float(np.hypot(0.5 * dw_w, dw_h))
            u0 = min(0.22, max(0.10, (0.04 + 0.85 * fl_w * np.sin(theta)) / dw_h))
            u1 = 0.88
            fl_len = snap((u1 - u0) * edge_len, 0.01)
            x_fl = (1.0 - u0) * 0.5 * dw_w + 0.35 * fl_w * np.cos(theta)
            z_fl = z_door + u0 * dw_h - 0.35 * fl_w * np.sin(theta)
            bp.add(PartSpec("door_flaps", "flap", "doorway", "accent",
                            {"type": "box", "size": [fl_w, 0.04, fl_len]},
                            attach="front_flaps",
                            pre=T(round(x_fl, 4), -0.5 * L - 0.025, round(z_fl, 4)) @ R(0.0, -np.degrees(theta), 0.0),
                            mirror_ops=["x"], world=np.eye(4)))

        # 4. Guy ropes slanting 35-55 deg from eaves/slope to ground pegs
        nr = p["n_ropes"]
        y_span = snap(0.76 * L, 0.01)
        y_start = -0.5 * y_span
        y_pitch = y_span / max(nr - 1, 1)
        z_attach = snap(hb + 0.42 * H, 0.01)
        x_attach = snap(0.5 * W * (1.0 - 0.42) - 0.02, 0.01)
        rad = np.radians(p["rope_deg"])
        x_peg = snap(x_attach + (z_attach - 0.03) / float(np.tan(rad)), 0.01)
        p_eave = np.array([x_attach, y_start, z_attach])
        p_peg = np.array([x_peg, y_start, 0.03])
        r_pose, r_len = rod_pose(p_peg, p_eave, sink0=0.02, sink1=0.04)
        r_arrays = [{"mode": "linear", "count": nr, "offset": [0.0, round(y_pitch, 4), 0.0]}] if nr > 1 else []
        bp.add(PartSpec("guy_ropes", "rope", "tent_body", "rope",
                        {"type": "cyl", "segments": lv["rope_seg"], "size": [rope_d, rope_d, round(r_len, 4)]},
                        attach="eave_to_peg", pre=r_pose, arrays=r_arrays,
                        mirror_ops=["x"], world=np.eye(4)))

        peg_pose = T(x_peg, y_start, 0.0) @ R(0.0, -15.0, 0.0)
        bp.add(PartSpec("pegs", "peg", "guy_ropes", "accent",
                        {"type": "cyl", "segments": 6, "size": [peg_d, peg_d, peg_h]},
                        attach="ground_anchor", pre=peg_pose, arrays=r_arrays,
                        mirror_ops=["x"], world=np.eye(4)))

    else:
        # Bell tent: circular/polygonal groundsheet + short vertical wall + cone roof + finial + vestibule
        r_tent = snap(0.5 * min(W, L), 0.01)
        n_seg = lv["bell_seg"]
        hw = p["h_wall"]
        h_cone = snap(max(0.75, H - hw), 0.01)

        bp.add(PartSpec("groundsheet", "base", None, "ground",
                        {"type": "cyl", "segments": n_seg, "size": [2.0 * (r_tent + 0.06), 2.0 * (r_tent + 0.06), hb]},
                        attach="ground", world=T(0.0, 0.0, 0.0)))

        w_det = cuts("z", max(1, lv["cuts"] // 2), 0.25, 0.75) if lv["cuts"] >= 2 else []
        bp.add(PartSpec("tent_wall", "wall", "groundsheet", "trim",
                        {"type": "cyl", "segments": n_seg, "size": [2.0 * r_tent, 2.0 * r_tent, hw]},
                        attach="stack_on_base", details=w_det, world=T(0.0, 0.0, hb)))

        z_roof = hb + hw - 0.03
        r_det = cuts("z", lv["cuts"], 0.15, 0.85) if lv["cuts"] else []
        bp.add(PartSpec("tent_roof", "roof", "tent_wall", "canvas",
                        {"type": "cone", "segments": n_seg, "size": [2.0 * (r_tent + 0.08), 2.0 * (r_tent + 0.08), h_cone]},
                        attach="stack_on_wall", details=r_det, world=T(0.0, 0.0, z_roof)))

        z_top = z_roof + h_cone
        fin_w = snap(max(0.08, 1.5 * pole_d), 0.005)
        bp.add(PartSpec("center_finial", "finial", "tent_roof", "accent",
                        {"type": "cyl", "segments": lv["seg"], "size": [fin_w, fin_w, snap(0.14, 0.01)]},
                        attach="roof_apex", world=T(0.0, 0.0, z_top - 0.04)))

        # Front vestibule doorway
        vw = snap(0.42 * r_tent, 0.01)
        vh = snap(hw + 0.42 * h_cone, 0.01)
        door_det = [("inset", {"faces": "side_-y", "width": round(max(f, 0.16 * vw), 4)})]  # framed door sheet
        bp.add(PartSpec("doorway", "door", "tent_wall", "trim",
                        {"type": "box", "size": [vw, snap(0.28 * r_tent, 0.01), vh]},
                        attach="front_vestibule", details=door_det, world=T(0.0, -r_tent - 0.06, hb + 0.02)))
        bp.add(PartSpec("door_pole", "pole", "doorway", "wood",
                        {"type": "cyl", "segments": lv["seg"], "size": [pole_d, pole_d, snap(vh + hb + 0.06, 0.01)]},
                        attach="front_pole", world=T(0.0, -r_tent - 0.06 - 0.14 * r_tent, 0.0)))

        # Guy ropes from roof eaves slanting 35-55 deg to pegs (mirrored x and y -> 4 corners, or 6)
        rad = np.radians(p["rope_deg"])
        z_eave = z_roof + 0.06
        r_eave = r_tent * 0.94
        r_peg = r_eave + (z_eave - 0.03) / float(np.tan(rad))
        ang = np.radians(32.0)
        p_eave = np.array([r_eave * np.cos(ang), r_eave * np.sin(ang), z_eave])
        p_peg = np.array([r_peg * np.cos(ang), r_peg * np.sin(ang), 0.03])
        r_pose, r_len = rod_pose(p_peg, p_eave, sink0=0.02, sink1=0.05)
        bp.add(PartSpec("guy_ropes", "rope", "tent_roof", "rope",
                        {"type": "cyl", "segments": lv["rope_seg"], "size": [rope_d, rope_d, round(r_len, 4)]},
                        attach="eave_to_peg", pre=r_pose, mirror_ops=["x", "y"], world=np.eye(4)))
        peg_pose = T(p_peg[0], p_peg[1], 0.0) @ R(0.0, -12.0, 32.0)
        bp.add(PartSpec("pegs", "peg", "guy_ropes", "accent",
                        {"type": "cyl", "segments": 6, "size": [peg_d, peg_d, peg_h]},
                        attach="ground_anchor", pre=peg_pose, mirror_ops=["x", "y"], world=np.eye(4)))

    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    return run_sampler(lambda _: _params(rng, budget, preset), _blueprint, budget, LEVELS, START[budget], cfg)
