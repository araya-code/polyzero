"""stone_gateway (buildings_structures): monumental stone gateway 3-10 m wide with two pillars or flanking
towers on plinths, an arch of tilted voussoir blocks (or lintel + relieving flat-arch voussoirs), upper parapet
with optional crenellations (linear row of merlons), optional raised iron portcullis bars, and optional sconces.

Tree: plinths -> pillars -> [towers -> tower_caps | parapet -> merlons];
      pillars -> imposts -> haunches -> lintel -> voussoirs;
      lintel -> portcullis_v -> portcullis_h; pillars -> sconces (part_mirror="x").
Contact & flush: plinths/pillars/imposts stack face-to-face with distinct widths; voussoirs sit cleanly around
the opening centered at (0, 0, z_spring) with 18+ mm mortar gaps; portcullis bars hang inside the inner 66%
of the opening; haunches and parapet are recessed in Y behind pillar and voussoir faces.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, snap
from ..parts_buildings_b import (
    bevel_op,
    cuts,
    ensure_distinct_colours,
    fit,
    min_extent,
    palette,
    rod_pose,
    run_sampler,
)

KIND = "stone_gateway"
FAMILY = "buildings_structures"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "thin", "open_frame", "hierarchy")

BASE = {
    "stone": "#8D9299",
    "trim": "#6B7078",
    "voussoir": "#A6AAB0",
    "keystone": "#B89B6A",
    "iron": "#2E333D",
    "accent": "#C87A28",
}
STONE_COLS = ("#8D9299", "#9E9585", "#7B7F87", "#A89B86", "#786E65")
TRIM_COLS = ("#6B7078", "#7A7062", "#585C64", "#8B7D6B")
ACCENT_COLS = ("#C87A28", "#B23A3A", "#D4A438", "#3B6B8C")

# Never run loopcut after bevel(all) on the same part (cuts bevel strips into slivers).
LEVELS = [
    {"bev": 0, "m_bev": 0, "v_bev": 0, "p_cuts": 0, "l_cuts": 0, "bar_seg": 4, "par_ext": False, "pil_ext": False},
    {"bev": 1, "m_bev": 1, "v_bev": 0, "p_cuts": 2, "l_cuts": 2, "bar_seg": 6, "par_ext": False, "pil_ext": False},
    {"bev": 1, "m_bev": 1, "v_bev": 1, "p_cuts": 3, "l_cuts": 3, "bar_seg": 6, "par_ext": False, "pil_ext": False},
    {"bev": 2, "m_bev": 1, "v_bev": 1, "p_cuts": 4, "l_cuts": 4, "bar_seg": 8, "par_ext": True, "pil_ext": False},
    {"bev": 2, "m_bev": 2, "v_bev": 1, "p_cuts": 6, "l_cuts": 6, "bar_seg": 10, "par_ext": True, "pil_ext": True},
    {"bev": 2, "m_bev": 2, "v_bev": 1, "p_cuts": 10, "l_cuts": 10, "bar_seg": 12, "par_ext": True, "pil_ext": True},
    {"bev": 2, "m_bev": 2, "v_bev": 1, "p_cuts": 14, "l_cuts": 14, "bar_seg": 14, "par_ext": True, "pil_ext": True},
    {"bev": 2, "m_bev": 2, "v_bev": 1, "p_cuts": 20, "l_cuts": 20, "bar_seg": 16, "par_ext": True, "pil_ext": True},
    {"bev": 2, "m_bev": 2, "v_bev": 1, "p_cuts": 26, "l_cuts": 26, "bar_seg": 16, "par_ext": True, "pil_ext": True},
]
START = {"small": 1, "medium": 6}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    hard = preset == "hard"
    p["W"] = snap(draw(rng, preset, 5.6, 3.2, 9.4), 0.1)
    p["open_frac"] = draw(rng, preset, 0.48, 0.40, 0.56)
    p["pil_d"] = snap(draw(rng, preset, 1.15, 0.72, 1.75), 0.05)
    p["h_spring"] = snap(p["W"] * draw(rng, preset, 0.44, 0.34, 0.56), 0.05)
    p["h_plinth"] = snap(draw(rng, preset, 0.34, 0.20, 0.52), 0.02)
    p["h_impost"] = snap(draw(rng, preset, 0.22, 0.14, 0.32), 0.02)

    p["style"] = "arch" if plain else ("arch" if chance(rng, 0.65) else "lintel")
    p["towers"] = False if plain else chance(rng, 0.45)
    p["tower_h"] = snap(draw(rng, preset, 1.65, 1.00, 2.50), 0.05)
    p["tower_roof"] = p["towers"] and chance(rng, 0.50)

    p["n_vous"] = 7 if plain else int(rng.choice([7, 9, 11]))
    p["h_vous"] = snap(draw(rng, preset, 0.42, 0.28, 0.58), 0.02)
    p["v_taper"] = round(draw(rng, preset, 1.30, 1.16, 1.48), 3)

    p["h_parapet"] = snap(draw(rng, preset, 0.68, 0.44, 1.05), 0.02)
    p["crenel"] = True if (plain or hard) else chance(rng, 0.78)
    p["n_merlons"] = 5 if plain else draw_int(rng, preset, 6, 4, 8)
    p["h_merlon"] = snap(draw(rng, preset, 0.42, 0.28, 0.62), 0.02)

    p["portcullis"] = True if (plain or hard) else chance(rng, 0.72)
    p["n_bars"] = 5 if plain else draw_int(rng, preset, 5, 4, 7)
    p["n_hbars"] = 2 if plain else draw_int(rng, preset, 2, 2, 3)
    p["bar_d"] = snap(draw(rng, preset, 0.055, 0.04, 0.08) * (0.80 if hard else 1.0), 0.005, low=0.036)
    p["port_drop"] = draw(rng, preset, 0.45, 0.30, 0.62)

    p["sconces"] = False if plain else (True if hard else chance(rng, 0.55))

    c = palette(rng, BASE, preset, 0.08)
    if not plain:
        c["stone"] = palette(rng, {"s": str(rng.choice(STONE_COLS))}, preset, 0.06)["s"]
        c["trim"] = palette(rng, {"t": str(rng.choice(TRIM_COLS))}, preset, 0.06)["t"]
        c["voussoir"] = c["trim"] if chance(rng, 0.35) else c["voussoir"]
        c["keystone"] = c["voussoir"] if (not hard and chance(rng, 0.45)) else c["keystone"]
        c["accent"] = palette(rng, {"a": str(rng.choice(ACCENT_COLS))}, preset, 0.06)["a"]
    used = ["stone", "trim", "voussoir", "keystone"] + (["iron"] if p["portcullis"] else []) + (["accent"] if p["sconces"] else [])
    ensure_distinct_colours(rng, c, used, (("trim", BASE["trim"]), ("iron", BASE["iron"]), ("keystone", BASE["keystone"])),
                            preset, 0.08)
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    W = p["W"]
    w_open = snap(W * p["open_frac"], 0.02)
    pw = snap(0.5 * (W - w_open), 0.02)
    pd = p["pil_d"]
    r_in = w_open / 2.0
    h_vous = p["h_vous"]
    h_spring = p["h_spring"]
    total_h = h_spring + r_in + h_vous + p["h_parapet"] + (p["tower_h"] if p["towers"] else p["h_merlon"])
    diag = float(np.linalg.norm([W + 0.5, pd + 0.5, total_h]))
    f = feature_floor(diag)
    m_ext = min_extent(diag, f)

    bp = Blueprint(KIND, budget, p["colours"])

    # 1. Plinths, pillars, imposts (mirror_ops=["x"] for left/right pair) ---------------------------------------
    pl_w = snap(pw + 0.22, 0.01)
    pl_d = snap(pd + 0.22, 0.01)
    h_pl = p["h_plinth"]
    x_pil = r_in + pw / 2.0
    pl_det = bevel_op(max(f, 0.14 * h_pl), h_pl, f, edges="top_ring", segments=lv["bev"]) if lv["bev"] else []
    bp.add(PartSpec("plinths", "plinth", None, "trim",
                    {"type": "box", "size": [pl_w, pl_d, h_pl]},
                    attach="ground", pre=T(x_pil, 0.0, 0.0), details=pl_det,
                    mirror_ops=["x"], world=np.eye(4)))

    h_imp = p["h_impost"]
    h_pil = snap(max(0.8, h_spring - h_pl - h_imp), 0.01)
    z_pil = h_pl
    p_det = cuts("z", lv["p_cuts"], 0.10, 0.90)
    strip_h = h_pil * 0.80 / (lv["p_cuts"] + 1)
    p_ins = max(f, 0.04)
    if lv["pil_ext"] and lv["p_cuts"] >= 2 and strip_h >= 4.0 * p_ins:
        p_det.append(("extrude", {"faces": "side_-y", "distance": round(max(f, 0.025), 4),
                                  "mode": "individual", "inset": round(p_ins, 4)}))
    bp.add(PartSpec("pillars", "pillar", "plinths", "stone",
                    {"type": "box", "size": [pw, pd, h_pil]},
                    attach="stack_on_plinth", pre=T(x_pil, 0.0, z_pil), details=p_det,
                    mirror_ops=["x"], world=np.eye(4)))

    z_imp = z_pil + h_pil
    imp_w = snap(pw + 0.18, 0.01)
    imp_d = snap(pd + 0.18, 0.01)
    imp_det = bevel_op(max(f, 0.14 * h_imp), h_imp, f, edges="all", segments=lv["bev"]) if lv["bev"] else []
    bp.add(PartSpec("imposts", "impost", "pillars", "trim",
                    {"type": "box", "size": [imp_w, imp_d, h_imp]},
                    attach="stack_on_pillar", pre=T(x_pil, 0.0, z_imp), details=imp_det,
                    mirror_ops=["x"], world=np.eye(4)))
    z_spring = z_imp + h_imp

    # 2. Arch / Lintel + Voussoirs + Haunches -------------------------------------------------------------------
    lintel_d = snap(0.74 * pd, 0.01)
    vous_d = snap(0.92 * pd, 0.01)
    if vous_d - lintel_d < 0.08:
        lintel_d = snap(vous_d - 0.08, 0.01)
    if pd - vous_d < 0.04:
        vous_d = snap(pd - 0.06, 0.01)
        if vous_d - lintel_d < 0.08:
            lintel_d = snap(vous_d - 0.08, 0.01)

    if p["style"] == "arch":
        # Crown lintel sits above the arch opening (clears R_in at x=0) and overlaps upper voussoirs
        z_l_bot = snap(z_spring + r_in + 0.06 * h_vous, 0.01)
        h_lintel = snap(max(0.30, 0.88 * h_vous + p["h_parapet"] * 0.45), 0.01)
        l_w = snap((w_open + 0.50 * pw) if p["towers"] else (W - 0.08), 0.01)

        if not p["towers"]:
            # Side spandrel piers continuing outer pillar silhouette cleanly up to lintel bottom (stacked)
            h_side_pier = snap(z_l_bot - z_spring, 0.01)
            bp.add(PartSpec("spandrel_piers", "wall", "imposts", "stone",
                            {"type": "box", "size": [snap(0.86 * pw, 0.01), lintel_d, h_side_pier]},
                            attach="stack_on_impost", pre=T(x_pil + 0.03 * pw, 0.0, z_spring),
                            details=cuts("z", max(1, lv["p_cuts"] // 2), 0.15, 0.85),
                            mirror_ops=["x"], world=np.eye(4)))
            lintel_parent = "spandrel_piers"
        else:
            lintel_parent = "imposts"

        l_det = cuts("x", lv["l_cuts"], 0.08, 0.92)
        bp.add(PartSpec("lintel", "lintel", lintel_parent, "stone",
                        {"type": "box", "size": [l_w, lintel_d, h_lintel]},
                        attach="span_piers", details=l_det, world=T(0.0, 0.0, z_l_bot)))
        z_above_lintel = z_l_bot + h_lintel

        # Spandrel/haunch wall filling the corner between the voussoir ring, lintel bottom, and pier/tower inner face
        x_wall_in = (r_in + 0.04) if p["towers"] else (r_in + 0.10 * pw)
        x_wall_out = (r_in + 0.04 + snap(pw + 0.28, 0.01)) if p["towers"] else (r_in + 0.96 * pw)
        dx_c = x_wall_in + 0.04
        dz_c = z_l_bot + 0.04 - z_spring
        d_c = float(np.hypot(dx_c, dz_c))
        r_out = r_in + h_vous
        if d_c > r_out + 0.08:
            nx, nz = dx_c / d_c, dz_c / d_c
            r_clear = r_in + 0.85 * h_vous
            haunch_t = snap(max(0.10, d_c - r_clear + 0.02), 0.01)
            r_mid = r_clear + 0.5 * haunch_t
            s_top = (z_l_bot + 0.02 - z_spring - r_clear * nz) / max(nx, 0.25)
            s_top_cap = (z_l_bot + h_lintel + p["h_parapet"] - 0.06 - z_spring - (r_clear + haunch_t) * nz) / max(nx, 0.25)
            s_top = min(s_top, s_top_cap)
            s_bot_x = (r_clear * nx - (x_wall_in + 0.02)) / max(nz, 0.25)
            s_bot_out = ((r_clear + haunch_t) * nx - (x_wall_out - 0.04)) / max(nz, 0.25)
            s_bot_z = (0.02 - r_clear * nz) / max(nx, 0.25)
            s_bot = max(s_bot_x, s_bot_out, s_bot_z)
            if s_top <= s_bot + 0.12:
                s_bot = s_top - 0.16
            p_bot = np.array([r_mid * nx - s_bot * nz, 0.0, z_spring + r_mid * nz + s_bot * nx])
            p_top = np.array([r_mid * nx - s_top * nz, 0.0, z_spring + r_mid * nz + s_top * nx])
            h_pose, h_len = rod_pose(p_bot, p_top)
            haunch_d = snap(0.5 * (lintel_d + vous_d), 0.01)
            bp.add(PartSpec("haunches", "spandrel", "lintel", "stone",
                            {"type": "box", "size": [haunch_t, haunch_d, round(h_len, 4)]},
                            attach="impost_to_lintel", pre=h_pose, mirror_ops=["x"], world=np.eye(4)))

        # Radial array of tilted voussoir blocks around (0, 0, 0), mirrored in X, then lifted to z_spring
        nv = p["n_vous"]
        n_side = (nv - 1) // 2
        d_ang = 180.0 / nv
        alpha_max = 90.0 - 0.5 * d_ang
        tan_half = float(np.tan(np.radians(0.5 * d_ang)))
        chord_in = 2.0 * r_in * tan_half
        chord_out = 2.0 * (r_in + h_vous) * tan_half
        v_w = snap(max(0.08, min(chord_in - 0.028, (chord_out - 0.028) / p["v_taper"])), 0.005)
        v_det = [("taper", {"axis": "z", "factor": p["v_taper"]})]
        if lv["v_bev"]:
            v_det += bevel_op(0.10 * min(v_w, vous_d, h_vous), min(v_w, vous_d, h_vous), f,
                              edges="all", segments=lv["v_bev"])
        v_pre = T(0.0, 0.0, r_in)
        bp.add(PartSpec("voussoirs", "voussoir", "lintel", "voussoir",
                        {"type": "box", "size": [v_w, vous_d, h_vous]},
                        attach="radial_arch", pre=v_pre, details=v_det,
                        arrays=[{"mode": "radial", "count": n_side, "axis": "y",
                                 "angle": round(alpha_max - d_ang, 4)}],
                        world=T(0.0, 0.0, z_spring) @ R(0.0, d_ang, 0.0), part_mirror="x"))

        # Distinct projecting keystone filling the crown slot (attached to lintel)
        k_w = snap(max(0.11, min(chord_in - 0.014, (chord_out - 0.014) / (p["v_taper"] * 1.05))), 0.005)
        k_d = snap(min(pd - 0.02, vous_d + 0.05), 0.005)
        k_h = snap(h_vous * 1.18, 0.005)
        k_det = [("taper", {"axis": "z", "factor": round(p["v_taper"] * 1.05, 3)})] + bevel_op(
            max(f, 0.10 * min(k_w, k_d)), min(k_w, k_d), f, edges="all", segments=max(1, lv["v_bev"]))
        bp.add(PartSpec("keystone", "keystone", "lintel", "keystone",
                        {"type": "box", "size": [k_w, k_d, k_h]},
                        attach="arch_crown", details=k_det, world=T(0.0, 0.0, z_spring + r_in - 0.04 * h_vous)))
        z_bar_top = z_l_bot + 0.18 * h_lintel
        z_bar_limit = z_spring - 0.05 * h_spring
    else:
        # Lintel style: tall stone lintel spanning imposts + fan of tilted flat-arch voussoirs across its face
        h_lintel = snap(max(0.56, 1.18 * h_vous + 0.22), 0.01)
        l_w = snap((w_open + 0.50 * pw) if p["towers"] else (W - 0.08), 0.01)
        l_det = cuts("x", lv["l_cuts"], 0.08, 0.92)
        bp.add(PartSpec("lintel", "lintel", "imposts", "stone",
                        {"type": "box", "size": [l_w, lintel_d, h_lintel]},
                        attach="stack_on_imposts", details=l_det, world=T(0.0, 0.0, z_spring)))
        z_above_lintel = z_spring + h_lintel

        # Flat-arch voussoirs fanning radially across lintel face around (0, 0, 0), lifted to z_focus
        nv = p["n_vous"]
        n_side = (nv - 1) // 2
        fan_half = 30.0
        r_focus = (w_open * 0.48) / float(np.tan(np.radians(fan_half)))
        z_crown_bot = z_spring + 0.18 * h_lintel
        z_focus = z_crown_bot - r_focus
        step_deg = (2.0 * fan_half) / max(nv - 1, 1)
        tan_half = float(np.tan(np.radians(0.5 * step_deg)))
        v_h_flat = snap(min(h_vous, 0.80 * h_lintel), 0.005)
        chord_in = 2.0 * r_focus * tan_half
        chord_out = 2.0 * (r_focus + v_h_flat) * tan_half
        v_w = snap(max(0.08, min(chord_in - 0.028, (chord_out - 0.028) / p["v_taper"])), 0.005)
        v_det = [("taper", {"axis": "z", "factor": p["v_taper"]})]
        if lv["v_bev"]:
            v_det += bevel_op(0.10 * min(v_w, vous_d, v_h_flat), min(v_w, vous_d, v_h_flat), f,
                              edges="all", segments=lv["v_bev"])
        v_pre = T(0.0, 0.0, r_focus)
        bp.add(PartSpec("voussoirs", "voussoir", "lintel", "voussoir",
                        {"type": "box", "size": [v_w, vous_d, v_h_flat]},
                        attach="flat_arch_on_lintel", pre=v_pre, details=v_det,
                        arrays=[{"mode": "radial", "count": n_side, "axis": "y",
                                 "angle": round(fan_half - step_deg, 4)}],
                        world=T(0.0, 0.0, z_focus) @ R(0.0, step_deg, 0.0), part_mirror="x"))
        k_w = snap(max(0.11, min(chord_in - 0.014, (chord_out - 0.014) / (p["v_taper"] * 1.05))), 0.005)
        k_d = snap(min(pd - 0.02, vous_d + 0.05), 0.005)
        k_h = snap(v_h_flat * 1.18, 0.005)
        k_det = [("taper", {"axis": "z", "factor": round(p["v_taper"] * 1.05, 3)})] + bevel_op(
            max(f, 0.10 * min(k_w, k_d)), min(k_w, k_d), f, edges="all", segments=max(1, lv["v_bev"]))
        bp.add(PartSpec("keystone", "keystone", "lintel", "keystone",
                        {"type": "box", "size": [k_w, k_d, k_h]},
                        attach="arch_crown", details=k_det, world=T(0.0, 0.0, z_crown_bot - 0.04 * v_h_flat)))
        z_bar_top = z_spring + 0.25 * h_lintel
        z_bar_limit = z_spring

    # 3. Parapet / Crenellations / Towers -----------------------------------------------------------------------
    par_w = snap((w_open + 0.30 * pw) if p["towers"] else (W - 0.18), 0.01)
    par_d = snap(0.84 * lintel_d, 0.01)
    if abs(par_d - lintel_d) < 0.03:
        par_d = snap(lintel_d - 0.05, 0.01)
    h_par = p["h_parapet"]
    par_cuts = max(1, lv["l_cuts"] // 2)
    par_det = cuts("x", par_cuts, 0.12, 0.88)
    par_strip = par_w * 0.76 / (par_cuts + 1)
    par_ins = max(f, 0.05)
    if lv["par_ext"] and par_strip >= 4.0 * par_ins and h_par >= 4.0 * par_ins:
        par_det.append(("extrude", {"faces": "side_-y", "distance": round(max(f, 0.03), 4),
                                    "mode": "individual", "inset": round(par_ins, 4)}))
    bp.add(PartSpec("parapet", "parapet", "lintel", "stone",
                    {"type": "box", "size": [par_w, par_d, h_par]},
                    attach="stack_on_lintel", details=par_det, world=T(0.0, 0.0, z_above_lintel)))
    z_par_top = z_above_lintel + h_par

    if p["towers"]:
        tw = snap(pw + 0.28, 0.01)
        td = snap(pd + 0.28, 0.01)
        z_tw_bot = z_imp + h_imp
        h_tw = snap(z_par_top + p["tower_h"] - z_tw_bot, 0.01)
        # Keep tower inner face outside the arch opening (r_in + 0.04) so it expands outward
        x_tw = snap(r_in + 0.04 + 0.5 * tw, 0.01)
        t_det = cuts("z", max(2, lv["p_cuts"] // 2), 0.20, 0.85)
        bp.add(PartSpec("towers", "tower", "imposts", "stone",
                        {"type": "box", "size": [tw, td, h_tw]},
                        attach="stack_on_imposts", pre=T(x_tw, 0.0, z_tw_bot),
                        details=t_det, mirror_ops=["x"], world=np.eye(4)))
        z_tw_top = z_tw_bot + h_tw
        if p["tower_roof"]:
            rw = snap(tw + 0.26, 0.01)
            rd = snap(td + 0.26, 0.01)
            rh = snap(0.85 * max(tw, td), 0.01)
            bp.add(PartSpec("tower_caps", "roof", "towers", "trim",
                            {"type": "cone", "segments": 4, "size": [rw, rd, rh]},
                            attach="stack_on_towers", pre=T(x_tw, 0.0, z_tw_top),
                            details=cuts("z", 2, 0.25, 0.75), mirror_ops=["x"], world=np.eye(4)))
        else:
            mw = snap(0.32 * tw, 0.01)
            md = snap(0.32 * td, 0.01)
            mh = snap(0.38 * min(tw, td), 0.01)
            ox = 0.5 * tw - 0.5 * mw - 0.02
            oy = 0.5 * td - 0.5 * md - 0.02
            tm_det = bevel_op(max(f, 0.12 * min(mw, md, mh)), min(mw, md, mh), f, edges="all", segments=1) \
                if lv["m_bev"] else []
            bp.add(PartSpec("tower_merlons", "merlon", "towers", "trim",
                            {"type": "box", "size": [mw, md, mh]},
                            attach="stack_on_towers", pre=T(x_tw + ox, oy, z_tw_top),
                            details=tm_det, mirror_ops=["x", "y"], world=np.eye(4)))

    if p["crenel"]:
        span_m = snap((2.0 * (x_pil - 0.5 * pw) - 0.20) if p["towers"] else (par_w - 0.12), 0.01)
        nm = p["n_merlons"] if not p["towers"] else max(3, p["n_merlons"] - 2)
        pitch_m = span_m / nm
        mw = snap(max(0.24, 0.58 * pitch_m), 0.01)
        md = snap(max(0.20, 0.80 * par_d), 0.01)
        mh = p["h_merlon"]
        m_span = (nm - 1) * pitch_m
        m_det = bevel_op(max(f, 0.10 * min(mw, md, mh)), min(mw, md, mh), f, edges="all", segments=lv["m_bev"]) \
            if lv["m_bev"] else []
        bp.add(PartSpec("merlons", "merlon", "parapet", "trim",
                        {"type": "box", "size": [mw, md, mh]},
                        attach="linear_on_parapet", pre=T(-m_span / 2.0, 0.0, z_par_top),
                        details=m_det,
                        arrays=[{"mode": "linear", "count": nm, "offset": [round(pitch_m, 4), 0.0, 0.0]}],
                        world=np.eye(4)))

    # 4. Portcullis (thin iron bars inside the open inner 66% of the gate) -------------------------------------
    if p["portcullis"]:
        bd = snap(max(p["bar_d"], m_ext), 0.004)
        bar_span = snap(0.66 * w_open, 0.01)
        nb = p["n_bars"]
        b_pitch = bar_span / max(nb - 1, 1)
        z_bar_bot = snap(h_spring * (1.0 - p["port_drop"]), 0.01)
        z_bar_bot = max(z_bar_bot, 0.55 * h_spring)
        if z_bar_limit - z_bar_bot < 0.55:
            z_bar_bot = snap(max(0.45, z_bar_limit - 0.65), 0.01)
        h_bar = snap(z_bar_top - z_bar_bot, 0.01)
        bp.add(PartSpec("portcullis_v", "portcullis", "lintel", "iron",
                        {"type": "cyl", "segments": lv["bar_seg"], "size": [bd, bd, h_bar]},
                        attach="hang_in_opening", pre=T(-bar_span / 2.0, 0.0, z_bar_bot),
                        arrays=[{"mode": "linear", "count": nb, "offset": [round(b_pitch, 4), 0.0, 0.0]}],
                        world=np.eye(4)))

        nh = p["n_hbars"]
        hz0 = snap(z_bar_bot + 0.14, 0.01)
        hz1 = snap(min(z_bar_limit - 0.12, z_bar_bot + 0.55 * (z_bar_limit - z_bar_bot)), 0.01)
        if hz1 - hz0 < 0.14:
            hz1 = snap(hz0 + 0.16, 0.01)
        hb_len = snap(bar_span + 1.8 * bd, 0.005)
        hb_d = snap(bd + 0.020, 0.004)
        hb_z = snap(max(0.75 * bd, m_ext), 0.004)
        h_arrays = [{"mode": "linear", "count": nh, "offset": [0.0, 0.0, round((hz1 - hz0) / max(nh - 1, 1), 4)]}] \
            if nh > 1 else []
        bp.add(PartSpec("portcullis_h", "portcullis", "portcullis_v", "iron",
                        {"type": "box", "size": [hb_len, hb_d, hb_z]},
                        attach="cross_bars", pre=T(0.0, 0.0, hz0),
                        arrays=h_arrays, world=np.eye(4)) if h_arrays else
               PartSpec("portcullis_h", "portcullis", "portcullis_v", "iron",
                        {"type": "box", "size": [hb_len, hb_d, hb_z]},
                        attach="cross_bars", world=T(0.0, 0.0, hz0)))

    # 5. Optional front wall sconces (part_mirror="x", small accent colour) -------------------------------------
    if p["sconces"]:
        y_face = -0.5 * pd
        z_sc = snap(h_pl + 0.62 * h_pil, 0.01)
        sw = snap(max(0.08, 0.10 * pw, 2.5 * f), 0.005)
        sd = snap(max(0.18, 0.16 * pd), 0.01)
        bp.add(PartSpec("sconce_arm", "sconce", "pillars", "iron",
                        {"type": "box", "size": [sw, sd + 0.04, sw]},
                        attach="front_pillar", world=T(x_pil, y_face - 0.5 * sd, z_sc),
                        part_mirror="x"))
        lw = snap(max(1.4 * sw, 0.12, 3.0 * f), 0.005)
        lh = snap(1.5 * lw, 0.005)
        bp.add(PartSpec("sconce_lantern", "lantern", "sconce_arm", "accent",
                        {"type": "cyl", "segments": 6, "size": [lw, lw, lh]},
                        attach="stack_on_sconce", world=T(x_pil, y_face - sd + 0.35 * lw, z_sc + sw)))

    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    return run_sampler(lambda _: _params(rng, budget, preset), _blueprint, budget, LEVELS, START[budget], cfg)
