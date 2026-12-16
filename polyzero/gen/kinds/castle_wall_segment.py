"""castle_wall_segment (buildings_structures): thick stone wall block with plinth, walkway cornice,
front/back parapets, linear row of crenellations (merlons), optional buttresses, arrow slits,
and optional end tower; 4-12 m long, 3-8 m tall.

Tree: plinth -> wall -> walkway -> parapet_f -> merlons;
      walkway -> parapet_b; wall -> buttresses; wall -> arrow_slits;
      plinth -> [end_tower -> tower_cap / tower_merlons].
Contact & flush: plinth sits on z=0; wall stacks on plinth; walkway stacks on wall;
parapets stack on walkway with distinct depths; merlons stay clear of end_tower;
arrow_slits sit between buttresses proud of wall face.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, T, chance, draw, draw_int, feature_floor, snap
from ..parts_buildings_b import (
    bevel_op,
    cuts,
    ensure_distinct_colours,
    min_extent,
    palette,
    run_sampler,
)

KIND = "castle_wall_segment"
FAMILY = "buildings_structures"
BUDGETS = ("small", "medium")
TAGS = ("array", "hierarchy")

BASE = {
    "stone": "#8A8D93",
    "trim": "#666A72",
    "merlon": "#9A9DA3",
    "slit": "#252930",
    "roof": "#6B3D36",
    "accent": "#C87A28",
}
STONE_COLS = ("#8A8D93", "#9C9282", "#767A82", "#A49784", "#746B62")
TRIM_COLS = ("#666A72", "#766C5E", "#545860", "#847766")
ROOF_COLS = ("#6B3D36", "#455464", "#4A5A48", "#5A4E46")
ACCENT_COLS = ("#C87A28", "#A83838", "#D4A438", "#3B6B8C")

LEVELS = [
    {"bev": 0, "m_bev": 0, "w_cuts_x": 0, "w_cuts_z": 0, "extrude": False},
    {"bev": 1, "m_bev": 1, "w_cuts_x": 2, "w_cuts_z": 2, "extrude": False},
    {"bev": 1, "m_bev": 1, "w_cuts_x": 4, "w_cuts_z": 3, "extrude": False},
    {"bev": 2, "m_bev": 1, "w_cuts_x": 6, "w_cuts_z": 4, "extrude": True},
    {"bev": 2, "m_bev": 2, "w_cuts_x": 8, "w_cuts_z": 6, "extrude": True},
    {"bev": 2, "m_bev": 2, "w_cuts_x": 12, "w_cuts_z": 8, "extrude": True},
    {"bev": 2, "m_bev": 2, "w_cuts_x": 16, "w_cuts_z": 12, "extrude": True},
    {"bev": 2, "m_bev": 2, "w_cuts_x": 22, "w_cuts_z": 16, "extrude": True},
    {"bev": 2, "m_bev": 2, "w_cuts_x": 28, "w_cuts_z": 20, "extrude": True},
]
START = {"small": 1, "medium": 6}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    hard = preset == "hard"
    p["L"] = snap(draw(rng, preset, 7.6, 4.6, 11.4), 0.1)
    p["H"] = snap(draw(rng, preset, 4.6, 3.2, 7.2), 0.05)
    p["D"] = snap(draw(rng, preset, 1.85, 1.35, 2.55), 0.05)
    p["h_plinth"] = snap(draw(rng, preset, 0.48, 0.30, 0.72), 0.02)
    p["h_walk"] = snap(draw(rng, preset, 0.22, 0.16, 0.32), 0.02)
    p["h_parapet"] = snap(draw(rng, preset, 0.72, 0.50, 1.00), 0.02)
    p["h_merlon"] = snap(draw(rng, preset, 0.44, 0.30, 0.62), 0.02)
    p["n_merlons"] = 5 if plain else draw_int(rng, preset, 6, 4, 8)

    p["buttresses"] = True if plain else chance(rng, 0.68)
    p["n_butt"] = 3 if plain else draw_int(rng, preset, 3, 2, 4)
    p["slits"] = True if (plain or hard) else chance(rng, 0.72)

    p["tower"] = False if plain else chance(rng, 0.48)
    p["tower_side"] = 1 if plain else int(rng.choice([-1, 1]))
    p["tower_h"] = snap(draw(rng, preset, 1.65, 1.10, 2.40), 0.05)
    p["tower_roof"] = p["tower"] and chance(rng, 0.50)
    p["banners"] = False if plain else (True if hard else chance(rng, 0.45))

    c = palette(rng, BASE, preset, 0.08)
    if not plain:
        c["stone"] = palette(rng, {"s": str(rng.choice(STONE_COLS))}, preset, 0.06)["s"]
        c["trim"] = palette(rng, {"t": str(rng.choice(TRIM_COLS))}, preset, 0.06)["t"]
        c["merlon"] = c["trim"] if chance(rng, 0.35) else c["merlon"]
        c["roof"] = palette(rng, {"r": str(rng.choice(ROOF_COLS))}, preset, 0.06)["r"]
        c["accent"] = palette(rng, {"a": str(rng.choice(ACCENT_COLS))}, preset, 0.06)["a"]
    used = ["stone", "trim", "merlon"] + (["slit"] if p["slits"] else []) + (["roof"] if p["tower_roof"] else []) + (["accent"] if p["banners"] else [])
    ensure_distinct_colours(rng, c, used, (("trim", BASE["trim"]), ("slit", BASE["slit"]), ("accent", BASE["accent"])),
                            preset, 0.08)
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    L, H, D = p["L"], p["H"], p["D"]
    h_pl = p["h_plinth"]
    h_walk = p["h_walk"]
    h_par = p["h_parapet"]
    total_h = H + h_walk + h_par + (p["tower_h"] if p["tower"] else p["h_merlon"])
    diag = float(np.linalg.norm([L + 1.5, D + 1.0, total_h]))
    f = feature_floor(diag)
    m_ext = min_extent(diag, f)

    bp = Blueprint(KIND, budget, p["colours"])

    # 1. Plinth + Main Wall --------------------------------------------------------------------------------------
    pl_w = snap(L + 0.24, 0.01)
    pl_d = snap(D + 0.24, 0.01)
    pl_det = bevel_op(max(f, 0.14 * h_pl), h_pl, f, edges="top_ring", segments=lv["bev"]) if lv["bev"] else []
    bp.add(PartSpec("plinth", "plinth", None, "trim",
                    {"type": "box", "size": [pl_w, pl_d, h_pl]},
                    attach="ground", details=pl_det, world=T(0.0, 0.0, 0.0)))

    h_wall = snap(H - h_pl, 0.01)
    w_det = cuts("x", lv["w_cuts_x"], 0.08, 0.92) + cuts("z", lv["w_cuts_z"], 0.10, 0.90)
    if lv["extrude"] and lv["w_cuts_x"] >= 4 and lv["w_cuts_z"] >= 3:
        cell_x = L * 0.84 / (lv["w_cuts_x"] + 1)
        cell_z = h_wall * 0.80 / (lv["w_cuts_z"] + 1)
        w_ins = max(f, 0.04)
        if min(cell_x, cell_z) >= 4.0 * w_ins:
            w_det.append(("extrude", {"faces": "side_-y", "distance": round(max(f, 0.025), 4),
                                      "mode": "individual", "inset": round(w_ins, 4)}))
    bp.add(PartSpec("wall", "wall", "plinth", "stone",
                    {"type": "box", "size": [L, D, h_wall]},
                    attach="stack_on_plinth", details=w_det, world=T(0.0, 0.0, h_pl)))

    # 2. Walkway cornice + Front & Back Parapets + Merlons -------------------------------------------------------
    walk_w = snap(L + 0.08, 0.01)
    walk_d = snap(D + 0.16, 0.01)
    wk_det = bevel_op(max(f, 0.14 * h_walk), h_walk, f, edges="all", segments=lv["bev"]) if lv["bev"] else []
    bp.add(PartSpec("walkway", "walkway", "wall", "trim",
                    {"type": "box", "size": [walk_w, walk_d, h_walk]},
                    attach="stack_on_wall", details=wk_det, world=T(0.0, 0.0, H)))

    z_par = H + h_walk
    par_fd = snap(max(0.28, 0.24 * D), 0.01)
    par_bd = snap(max(0.22, 0.18 * D), 0.01)
    y_pf = snap(-0.5 * walk_d + 0.5 * par_fd + 0.02, 0.01)
    y_pb = snap(0.5 * walk_d - 0.5 * par_bd - 0.02, 0.01)

    # Clear span if end tower is present
    tw = snap(max(D + 0.45, 2.2), 0.01)
    td = snap(D + 0.48, 0.01)
    x_tw = snap(p["tower_side"] * (0.5 * L - 0.10 * tw), 0.01)
    if p["tower"]:
        x_lo = -0.5 * L + 0.06 if p["tower_side"] > 0 else (x_tw + 0.5 * tw + 0.06)
        x_hi = (x_tw - 0.5 * tw - 0.06) if p["tower_side"] > 0 else 0.5 * L - 0.06
    else:
        x_lo, x_hi = -0.5 * L + 0.06, 0.5 * L - 0.06
    par_span = snap(max(1.8, x_hi - x_lo), 0.01)
    x_par = snap(0.5 * (x_lo + x_hi), 0.01)

    bp.add(PartSpec("parapet_f", "parapet", "walkway", "stone",
                    {"type": "box", "size": [par_span, par_fd, h_par]},
                    attach="front_parapet", details=cuts("x", max(1, lv["w_cuts_x"] // 2), 0.12, 0.88),
                    world=T(x_par, y_pf, z_par)))
    bp.add(PartSpec("parapet_b", "parapet", "walkway", "stone",
                    {"type": "box", "size": [par_span, par_bd, snap(0.55 * h_par, 0.01)]},
                    attach="back_curb", world=T(x_par, y_pb, z_par)))

    nm = p["n_merlons"] if not p["tower"] else max(3, p["n_merlons"] - 2)
    pitch_m = (par_span - 0.16) / nm
    mw = snap(max(0.24, 0.56 * pitch_m), 0.01)
    md = snap(max(0.20, par_fd - 0.05), 0.01)
    mh = p["h_merlon"]
    m_span = (nm - 1) * pitch_m
    m_det = bevel_op(max(f, 0.10 * min(mw, md, mh)), min(mw, md, mh), f, edges="all", segments=lv["m_bev"]) \
        if lv["m_bev"] else []
    bp.add(PartSpec("merlons", "merlon", "parapet_f", "merlon",
                    {"type": "box", "size": [mw, md, mh]},
                    attach="linear_on_parapet", pre=T(x_par - 0.5 * m_span, y_pf, z_par + h_par),
                    details=m_det,
                    arrays=[{"mode": "linear", "count": nm, "offset": [round(pitch_m, 4), 0.0, 0.0]}],
                    world=np.eye(4)))

    # 3. Optional Buttresses & Arrow Slits on front (-Y) face ----------------------------------------------------
    wall_clear_span = par_span
    nb = p["n_butt"]
    if p["tower"]:
        nb = max(2, nb - 1)
    b_pitch = (wall_clear_span - 0.55) / max(nb - 1, 1)
    bx_start = x_par - 0.5 * (nb - 1) * b_pitch
    if p["buttresses"]:
        bw = snap(max(0.28, min(0.55, 0.24 * b_pitch)), 0.01)
        bd = snap(max(0.32, 0.26 * D), 0.01)
        bh = snap(0.76 * h_wall, 0.01)
        b_det = [("taper", {"axis": "z", "factor": 0.72})]
        if lv["bev"]:
            b_det += bevel_op(max(f, 0.08 * min(bw, bd)), min(bw, bd), f, edges="all", segments=1)
        b_arr = [{"mode": "linear", "count": nb, "offset": [round(b_pitch, 4), 0.0, 0.0]}] if nb > 1 else []
        bp.add(PartSpec("buttresses", "buttress", "wall", "trim",
                        {"type": "box", "size": [bw, bd, bh]},
                        attach="front_buttress", pre=T(bx_start, -0.5 * D - 0.5 * bd + 0.08, h_pl + 0.03),
                        details=b_det, arrays=b_arr, world=np.eye(4)))

    if p["slits"]:
        n_slits = max(1, nb - 1) if p["buttresses"] else max(2, nb)
        sx_start = (bx_start + 0.5 * b_pitch) if p["buttresses"] else bx_start
        s_pitch = b_pitch
        sw = snap(max(0.10, 2.4 * m_ext), 0.01)
        sh = snap(min(0.95, 0.34 * h_wall), 0.01)
        sz = snap(h_pl + 0.52 * h_wall, 0.01)
        if n_slits > 1:
            s_arr = [{"mode": "linear", "count": n_slits, "offset": [round(s_pitch, 4), 0.0, 0.0]}]
            bp.add(PartSpec("arrow_slits", "slit", "wall", "slit",
                            {"type": "box", "size": [sw, 0.08, sh]},
                            attach="front_slit", pre=T(sx_start, -0.5 * D - 0.01, sz),
                            arrays=s_arr, world=np.eye(4)))
        else:
            bp.add(PartSpec("arrow_slits", "slit", "wall", "slit",
                            {"type": "box", "size": [sw, 0.08, sh]},
                            attach="front_slit", world=T(sx_start, -0.5 * D - 0.01, sz)))

    # 4. Optional End Tower --------------------------------------------------------------------------------------
    if p["tower"]:
        z_tw_bot = snap(max(0.04, h_pl - 0.04), 0.01)
        h_tw = snap(z_par + p["tower_h"] - z_tw_bot, 0.01)
        t_det = cuts("z", max(2, lv["w_cuts_z"] // 2), 0.18, 0.82)
        bp.add(PartSpec("end_tower", "tower", "plinth", "stone",
                        {"type": "box", "size": [tw, td, h_tw]},
                        attach="end_tower", details=t_det, world=T(x_tw, 0.0, z_tw_bot)))
        z_tw_top = z_tw_bot + h_tw
        if p["tower_roof"]:
            rw = snap(tw + 0.28, 0.01)
            rd = snap(td + 0.28, 0.01)
            rh = snap(0.80 * max(tw, td), 0.01)
            bp.add(PartSpec("tower_cap", "roof", "end_tower", "roof",
                            {"type": "cone", "segments": 4, "size": [rw, rd, rh]},
                            attach="stack_on_tower", details=cuts("z", 2, 0.25, 0.75),
                            world=T(x_tw, 0.0, z_tw_top)))
        else:
            tmw = snap(0.30 * tw, 0.01)
            tmd = snap(0.30 * td, 0.01)
            tmh = snap(0.36 * min(tw, td), 0.01)
            ox = 0.5 * tw - 0.5 * tmw - 0.02
            oy = 0.5 * td - 0.5 * tmd - 0.02
            tm_det = bevel_op(max(f, 0.12 * min(tmw, tmd, tmh)), min(tmw, tmd, tmh), f, edges="all", segments=1) \
                if lv["m_bev"] else []
            bp.add(PartSpec("tower_merlons", "merlon", "end_tower", "merlon",
                            {"type": "box", "size": [tmw, tmd, tmh]},
                            attach="stack_on_tower", pre=T(ox, oy, z_tw_top),
                            details=tm_det, mirror_ops=["x", "y"], world=T(x_tw, 0.0, 0.0)))

    # 5. Optional Accent Banners / Shields (small_colour) --------------------------------------------------------
    if p["banners"]:
        bw_a = snap(max(0.22, 0.08 * par_span), 0.01)
        bh_a = snap(min(0.65, 0.22 * h_wall), 0.01)
        bp.add(PartSpec("wall_banners", "banner", "wall", "accent",
                        {"type": "box", "size": [bw_a, 0.06, bh_a]},
                        attach="front_banner",
                        world=T(x_par, -0.5 * D - 0.02, h_pl + 0.78 * h_wall - 0.5 * bh_a)))

    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    return run_sampler(lambda _: _params(rng, budget, preset), _blueprint, budget, LEVELS, START[budget], cfg)
