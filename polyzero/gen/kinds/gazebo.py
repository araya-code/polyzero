"""gazebo (buildings_structures): 6- or 8-sided floor with 1-3 concentric steps, posts in a radial ring,
low railing with balusters (leaving an entrance bay open), roof plate, cone/pyramid roof (optional upper tier)
with finial; 3-6 m across.

Tree: step_0 -> [step_1 -> [step_2 ->]] floor -> posts [-> post_collars];
      posts -> rail_bot -> balusters; posts -> rail_top;
      posts -> roof_plate -> roof [-> cupola] -> finial_base -> finial.
Contact: concentric steps/floor/roof/finial stack face-to-face; posts sink 20-30 mm into floor and roof_plate;
railing ends sink into adjacent posts without crossing inside the post; balusters stack between rail_bot and rail_top.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, snap
from ..parts_buildings_b import (
    bevel_op,
    cuts,
    ensure_distinct_colours,
    fit,
    min_extent,
    ngon_size,
    ngon_vertices,
    palette,
    run_sampler,
)

KIND = "gazebo"
FAMILY = "buildings_structures"
BUDGETS = ("small", "medium")
TAGS = ("array", "thin", "axisym", "open_frame", "hierarchy")

BASE = {
    "stone": "#9A9B96",
    "floor": "#B89A74",
    "wood": "#7A5234",
    "rail": "#EDE6D6",
    "roof": "#5B6470",
    "accent": "#C89B3C",
}
STONE_COLS = ("#9A9B96", "#868A8E", "#B2A898", "#7A7E84")
WOOD_COLS = ("#7A5234", "#92623E", "#5C3D26", "#EDE6D6")
ROOF_COLS = ("#5B6470", "#7E3E36", "#3E5A4C", "#4A4E5A")
ACCENT_COLS = ("#C89B3C", "#B86B35", "#3A3F4B", "#A63B32")

# step_bevel, post_bevel, post_cuts, bal_cuts, roof_cuts, finial_seg, shingle_extrude
LEVELS = [
    {"s_bev": 0, "p_bev": 0, "p_cuts": 0, "b_cuts": 0, "r_cuts": 0, "f_seg": 6, "shingle": False},
    {"s_bev": 1, "p_bev": 1, "p_cuts": 0, "b_cuts": 0, "r_cuts": 1, "f_seg": 8, "shingle": False},
    {"s_bev": 1, "p_bev": 1, "p_cuts": 1, "b_cuts": 1, "r_cuts": 2, "f_seg": 8, "shingle": False},
    {"s_bev": 2, "p_bev": 1, "p_cuts": 2, "b_cuts": 2, "r_cuts": 3, "f_seg": 10, "shingle": False},
    {"s_bev": 2, "p_bev": 2, "p_cuts": 2, "b_cuts": 3, "r_cuts": 4, "f_seg": 12, "shingle": False},
    {"s_bev": 2, "p_bev": 2, "p_cuts": 3, "b_cuts": 4, "r_cuts": 5, "f_seg": 12, "shingle": True},
    {"s_bev": 2, "p_bev": 2, "p_cuts": 4, "b_cuts": 5, "r_cuts": 6, "f_seg": 14, "shingle": True},
    {"s_bev": 2, "p_bev": 2, "p_cuts": 5, "b_cuts": 7, "r_cuts": 8, "f_seg": 16, "shingle": True},
    {"s_bev": 2, "p_bev": 2, "p_cuts": 7, "b_cuts": 9, "r_cuts": 10, "f_seg": 16, "shingle": True},
]
START = {"small": 1, "medium": 5}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    hard = preset == "hard"
    p["D"] = snap(draw(rng, preset, 4.2, 3.0, 5.8), 0.05)
    if plain:
        p["n"] = 8
    elif hard:
        p["n"] = 8 if chance(rng, 0.78) else 6
    else:
        p["n"] = 8 if chance(rng, 0.55) else 6
    p["n_steps"] = 2 if plain else draw_int(rng, preset, 2, 1, 3)
    p["h_step"] = snap(draw(rng, preset, 0.16, 0.12, 0.21), 0.01)
    p["tread"] = snap(draw(rng, preset, 0.28, 0.22, 0.38), 0.01)
    p["h_floor"] = snap(draw(rng, preset, 0.18, 0.14, 0.24), 0.01)

    p["h_post"] = snap(draw(rng, preset, 2.35, 1.95, 2.85), 0.05)
    p["post_w"] = snap(draw(rng, preset, 0.16, 0.12, 0.22), 0.01)
    p["post_round"] = False if plain else chance(rng, 0.4)
    p["collars"] = False if plain else chance(rng, 0.55)

    p["rail_h"] = snap(draw(rng, preset, 0.85, 0.68, 1.02), 0.02)
    p["rail_bar"] = snap(draw(rng, preset, 0.06, 0.045, 0.085) * (0.82 if hard else 1.0), 0.005, low=0.04)
    p["bal_w"] = snap(draw(rng, preset, 0.048, 0.036, 0.068) * (0.78 if hard else 1.0), 0.004, low=0.032)
    p["n_bal"] = 3 if plain else draw_int(rng, preset, 3, 2, 5)
    p["open_bays"] = 1 if (plain or hard or chance(rng, 0.7)) else 2

    p["overhang"] = snap(draw(rng, preset, 0.28, 0.18, 0.42), 0.01)
    p["h_plate"] = snap(draw(rng, preset, 0.12, 0.09, 0.16), 0.01)
    p["h_roof"] = snap(draw(rng, preset, 1.35, 0.90, 1.95), 0.05)
    p["two_tier"] = False if plain else chance(rng, 0.35 if budget == "medium" else 0.20)
    p["finial_style"] = "cone" if plain else ("sphere" if chance(rng, 0.45) else "cone")
    p["finial_h"] = snap(draw(rng, preset, 0.42, 0.26, 0.62), 0.02)

    c = palette(rng, BASE, preset, 0.08)
    if not plain:
        c["stone"] = palette(rng, {"s": str(rng.choice(STONE_COLS))}, preset, 0.06)["s"]
        c["wood"] = palette(rng, {"w": str(rng.choice(WOOD_COLS))}, preset, 0.06)["w"]
        c["rail"] = c["wood"] if chance(rng, 0.4) else c["rail"]
        c["roof"] = palette(rng, {"r": str(rng.choice(ROOF_COLS))}, preset, 0.06)["r"]
        c["accent"] = palette(rng, {"a": str(rng.choice(ACCENT_COLS))}, preset, 0.06)["a"]
    used = ["stone", "floor", "wood", "rail", "roof", "accent"]
    ensure_distinct_colours(rng, c, used, (("roof", BASE["roof"]), ("wood", BASE["wood"]), ("accent", BASE["accent"])),
                            preset, 0.08)
    if c["accent"] in (c["roof"], c["wood"], c["stone"]):
        c["accent"] = BASE["accent"] if BASE["accent"] not in (c["roof"], c["wood"]) else "#C89B3C"
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    n = p["n"]
    r_floor = p["D"] / 2.0
    n_steps = p["n_steps"]
    r_base = r_floor + n_steps * p["tread"]
    total_h = n_steps * p["h_step"] + p["h_floor"] + p["h_post"] + p["h_plate"] + p["h_roof"] + p["finial_h"]
    diag = float(np.linalg.norm([2.0 * (r_base + p["overhang"]), 2.0 * (r_base + p["overhang"]), total_h]))
    f = feature_floor(diag)
    m_ext = min_extent(diag, f)

    bp = Blueprint(KIND, budget, p["colours"])

    # 1. Concentric N-gon steps + floor --------------------------------------------------------------------------
    z = 0.0
    parent = None
    for i in range(n_steps):
        ri = r_floor + (n_steps - i) * p["tread"]
        hi = p["h_step"]
        sz = ngon_size(ri, n, hi)
        sdet = bevel_op(max(f, 0.16 * hi), hi, f, edges="top_ring", segments=lv["s_bev"]) if lv["s_bev"] else []
        name = f"step_{i}"
        bp.add(PartSpec(name, "step", parent, "stone",
                        {"type": "cyl", "segments": n, "size": sz},
                        attach="ground" if parent is None else "stack_on_top",
                        details=sdet, world=T(0.0, 0.0, z)))
        z += hi
        parent = name

    f_sz = ngon_size(r_floor, n, p["h_floor"])
    fdet = bevel_op(max(f, 0.14 * p["h_floor"]), p["h_floor"], f, edges="top_ring", segments=lv["s_bev"]) \
        if lv["s_bev"] else []
    bp.add(PartSpec("floor", "floor", parent, "floor",
                    {"type": "cyl", "segments": n, "size": f_sz},
                    attach="stack_on_top", details=fdet, world=T(0.0, 0.0, z)))
    z_floor_top = z + p["h_floor"]

    # 2. Radial posts --------------------------------------------------------------------------------------------
    pw = snap(max(p["post_w"], 1.15 * m_ext), 0.005)
    # Place posts strictly inside the floor corners
    verts_floor = ngon_vertices(f_sz[0], f_sz[1], n)
    r_actual_corner = float(np.linalg.norm(verts_floor[0]))
    r_post = snap(r_actual_corner - 0.85 * pw - 0.08, 0.005)
    sink_bot = snap(max(0.02, 0.20 * p["h_floor"]), 0.005)
    sink_top = snap(max(0.02, 0.22 * p["h_plate"]), 0.005)
    hp_total = snap(p["h_post"] + sink_bot + sink_top, 0.005)

    phi0 = -90.0 - 180.0 / n
    post_prim = ({"type": "cyl", "segments": 8 if lv["p_bev"] >= 2 else 6, "size": [pw, pw, hp_total]}
                 if p["post_round"] else {"type": "box", "size": [pw, pw, hp_total]})
    pdet = []
    if lv["p_bev"] and not p["post_round"]:
        w = fit(max(f, 0.14 * pw), pw, f)
        if w:
            pdet.append(("bevel", {"edges": "all", "width": w, "segments": lv["p_bev"]}))
    pdet += cuts("z", lv["p_cuts"], 0.12, 0.88)
    radial_all = [{"mode": "radial", "count": n, "axis": "z", "angle": 360}]
    bp.add(PartSpec("posts", "post", "floor", "wood", post_prim, attach="sunk_in_floor",
                    pre=T(r_post, 0.0, z_floor_top - sink_bot),
                    details=pdet, arrays=list(radial_all), world=R(0.0, 0.0, phi0)))

    if p["collars"]:
        cw = snap(1.38 * pw, 0.005)
        ch = snap(max(0.06, 0.45 * pw, 2.5 * f), 0.005)
        c_prim = ({"type": "cyl", "segments": 8, "size": [cw, cw, ch]}
                  if p["post_round"] else {"type": "box", "size": [cw, cw, ch]})
        cdet = bevel_op(max(f, 0.16 * ch), ch, f, edges="top_ring", segments=1) if lv["p_bev"] else []
        bp.add(PartSpec("post_bases", "collar", "posts", "stone", c_prim, attach="stack_on_floor",
                        pre=T(r_post, 0.0, z_floor_top), details=cdet,
                        arrays=list(radial_all), world=R(0.0, 0.0, phi0)))

    # 3. Low railing (1 open bay on -Y, or 2 opposite open bays on -Y and +Y) + balusters ----------------------
    r_mid = r_post * float(np.cos(np.pi / n))
    l_chord = 2.0 * r_post * float(np.sin(np.pi / n))
    rb = snap(max(p["rail_bar"], m_ext), 0.005)
    bw = snap(max(p["bal_w"], m_ext), 0.004)

    # Rail ends sink 0.15*pw inside the post face and stay 0.35*pw away from the post center (no copy overlap)
    l_rail = snap(l_chord - 0.70 * pw, 0.005)
    # Keep railing rails strictly inside the post width or protruding cleanly without flush sides
    rail_w = snap(max(rb, 0.55 * pw), 0.005)
    if abs(rail_w - pw) < 0.02:
        rail_w = snap(0.65 * pw, 0.005)

    z_rail_bot = snap(z_floor_top + 0.12, 0.01)
    z_rail_top = snap(z_floor_top + p["rail_h"], 0.01)
    # Make sure bottom rail does not collide with post_bases collar if present
    if p["collars"]:
        z_rail_bot = snap(max(z_rail_bot, z_floor_top + 0.45 * pw + 0.06), 0.01)
    if z_rail_top - z_rail_bot < 0.32:
        z_rail_top = snap(z_rail_bot + 0.36, 0.01)

    r_det = bevel_op(max(f, 0.15 * min(rail_w, rb)), min(rail_w, rb), f, edges="all", segments=1) if lv["p_bev"] else []

    z_bal_bot = z_rail_bot + rb
    h_bal = snap(z_rail_top - rb - z_bal_bot, 0.005, low=0.10)
    span_bal = l_chord - 1.30 * pw - 2.0 * bw
    n_bal = p["n_bal"]
    if span_bal < 0.25:
        n_bal = 2
        span_bal = max(0.14, l_chord - 1.20 * pw - bw)
    bal_step = span_bal / max(n_bal - 1, 1)
    bdet = cuts("z", lv["b_cuts"], 0.12, 0.88)

    if p["open_bays"] == 1:
        n_bays = n - 1
        bay_angle = (n_bays - 1) * (360.0 / n)
        bay_radial = [{"mode": "radial", "count": n_bays, "axis": "z", "angle": round(bay_angle, 4)}]
        bay_world = R(0.0, 0.0, -90.0 + 360.0 / n)
        bp.add(PartSpec("rail_bot", "rail", "posts", "rail",
                        {"type": "box", "size": [rail_w, l_rail, rb]},
                        attach="between_posts", pre=T(r_mid, 0.0, z_rail_bot),
                        details=list(r_det), arrays=list(bay_radial), world=bay_world))
        bp.add(PartSpec("rail_top", "rail", "posts", "rail",
                        {"type": "box", "size": [snap(rail_w + 0.02, 0.005), l_rail, rb]},
                        attach="between_posts", pre=T(r_mid, 0.0, z_rail_top - rb),
                        details=list(r_det), arrays=list(bay_radial), world=bay_world))
        bal_arrays = [{"mode": "linear", "count": n_bal, "offset": [0.0, round(bal_step, 4), 0.0]}] + list(bay_radial)
        bp.add(PartSpec("balusters", "baluster", "rail_bot", "rail",
                        {"type": "box", "size": [bw, bw, h_bal]},
                        attach="between_rails", pre=T(r_mid, -span_bal / 2.0, z_bal_bot),
                        details=bdet, arrays=bal_arrays, world=bay_world))
    else:
        n_side = (n - 2) // 2
        bay_angle = (n_side - 1) * (360.0 / n)
        start_deg = -0.5 * bay_angle
        bay_radial = [{"mode": "radial", "count": n_side, "axis": "z", "angle": round(bay_angle, 4)}]
        bp.add(PartSpec("rail_bot", "rail", "posts", "rail",
                        {"type": "box", "size": [rail_w, l_rail, rb]},
                        attach="between_posts", pre=R(0.0, 0.0, start_deg) @ T(r_mid, 0.0, z_rail_bot),
                        details=list(r_det), arrays=list(bay_radial), mirror_ops=["x"], world=np.eye(4)))
        bp.add(PartSpec("rail_top", "rail", "posts", "rail",
                        {"type": "box", "size": [snap(rail_w + 0.02, 0.005), l_rail, rb]},
                        attach="between_posts", pre=R(0.0, 0.0, start_deg) @ T(r_mid, 0.0, z_rail_top - rb),
                        details=list(r_det), arrays=list(bay_radial), mirror_ops=["x"], world=np.eye(4)))
        bal_arrays = [{"mode": "linear", "count": n_bal, "offset": [0.0, round(bal_step, 4), 0.0]}] + list(bay_radial)
        bp.add(PartSpec("balusters_e", "baluster", "rail_bot", "rail",
                        {"type": "box", "size": [bw, bw, h_bal]},
                        attach="between_rails", pre=T(r_mid, -span_bal / 2.0, z_bal_bot),
                        details=list(bdet), arrays=list(bal_arrays), world=R(0.0, 0.0, start_deg)))
        bp.add(PartSpec("balusters_w", "baluster", "rail_bot", "rail",
                        {"type": "box", "size": [bw, bw, h_bal]},
                        attach="between_rails", pre=T(r_mid, -span_bal / 2.0, z_bal_bot),
                        details=list(bdet), arrays=list(bal_arrays), world=R(0.0, 0.0, 180.0 + start_deg)))

    # 4. Roof plate + Roof (+ optional second tier) + Finial ----------------------------------------------------
    z_plate = z_floor_top + p["h_post"]
    r_plate = snap(r_actual_corner + 0.08, 0.005)
    plate_sz = ngon_size(r_plate, n, p["h_plate"])
    plate_det = bevel_op(max(f, 0.16 * p["h_plate"]), p["h_plate"], f, edges="top_ring", segments=1) \
        if lv["s_bev"] else []
    bp.add(PartSpec("roof_plate", "eave", "posts", "wood",
                    {"type": "cyl", "segments": n, "size": plate_sz},
                    attach="stack_on_posts", details=plate_det, world=T(0.0, 0.0, z_plate)))
    z_roof = z_plate + p["h_plate"]

    r_roof = r_plate + p["overhang"]
    roof_sz = ngon_size(r_roof, n, p["h_roof"])
    r_det = cuts("z", lv["r_cuts"], 0.10, 0.88)
    if lv["shingle"] and lv["r_cuts"] >= 2:
        r_det.append(("extrude", {"faces": "side", "distance": round(max(f, 0.022), 4),
                                  "mode": "individual", "inset": round(max(f, 0.025), 4)}))
    bp.add(PartSpec("roof", "roof", "roof_plate", "roof",
                    {"type": "cone", "segments": n, "size": roof_sz},
                    attach="stack_on_eave", details=r_det, world=T(0.0, 0.0, z_roof)))

    roof_top = z_roof + p["h_roof"]
    parent_fin = "roof"
    if p["two_tier"]:
        h_t1 = snap(0.42 * p["h_roof"], 0.01)
        z_cap = z_roof + snap(0.62 * p["h_roof"], 0.01)
        r_cap = snap(0.46 * r_roof, 0.01)
        # Neck cylinder sits inside roof cone and supports upper tier roof
        neck_r = snap(0.32 * r_roof, 0.01)
        neck_h = snap(0.24 * p["h_roof"], 0.01)
        z_neck = z_roof + snap(0.55 * p["h_roof"], 0.01)
        bp.add(PartSpec("cupola_neck", "cupola", "roof", "wood",
                        {"type": "cyl", "segments": n, "size": ngon_size(neck_r, n, neck_h)},
                        attach="sunk_in_roof", world=T(0.0, 0.0, z_neck)))
        z_cap = z_neck + neck_h
        bp.add(PartSpec("cupola_roof", "roof", "cupola_neck", "roof",
                        {"type": "cone", "segments": n, "size": ngon_size(r_cap, n, h_t1)},
                        attach="stack_on_cupola", details=cuts("z", max(1, lv["r_cuts"] // 2), 0.15, 0.85),
                        world=T(0.0, 0.0, z_cap)))
        roof_top = z_cap + h_t1
        parent_fin = "cupola_roof"
        top_cone_r = r_cap
        top_cone_h = h_t1
    else:
        top_cone_r = r_roof
        top_cone_h = p["h_roof"]

    # Finial collar + finial spire/orb
    sink_peak = snap(max(0.06, 0.12 * top_cone_h), 0.005)
    r_at_sink = top_cone_r * (sink_peak / top_cone_h)
    r_fbase = snap(max(r_at_sink * 1.35, 0.14, 3.0 * m_ext), 0.005)
    h_fbase = snap(max(0.07, 0.25 * p["finial_h"], 2.5 * f), 0.005)
    fb_det = bevel_op(max(f, 0.18 * h_fbase), h_fbase, f, edges="top_ring", segments=1) if lv["s_bev"] else []
    z_fbase = roof_top - sink_peak
    bp.add(PartSpec("finial_base", "finial_base", parent_fin, "accent",
                    {"type": "cyl", "segments": n, "size": ngon_size(r_fbase, n, h_fbase)},
                    attach="sunk_on_peak", details=fb_det, world=T(0.0, 0.0, z_fbase)))

    z_fin = z_fbase + h_fbase
    d_fin = snap(max(0.65 * r_fbase * 2.0, 2.5 * m_ext), 0.005)
    h_fin = snap(max(p["finial_h"] - h_fbase, 3.0 * f, 0.16), 0.005)
    if p["finial_style"] == "sphere":
        f_prim = {"type": "uvsphere", "segments": lv["f_seg"], "rings": max(4, lv["f_seg"] // 2),
                  "size": [d_fin, d_fin, d_fin]}
        bp.add(PartSpec("finial", "finial", "finial_base", "accent", f_prim,
                        attach="stack_on_finial_base", world=T(0.0, 0.0, z_fin - 0.15 * d_fin)))
    else:
        f_prim = {"type": "cone", "segments": lv["f_seg"], "size": [d_fin, d_fin, h_fin]}
        bp.add(PartSpec("finial", "finial", "finial_base", "accent", f_prim,
                        attach="stack_on_finial_base", world=T(0.0, 0.0, z_fin)))

    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    return run_sampler(lambda _: _params(rng, budget, preset), _blueprint, budget, LEVELS, START[budget], cfg)
