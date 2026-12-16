"""hourglass (medieval_fantasy, held-out): two glass bulbs (tapered cylinders meeting at a waist neck)
between top and bottom plates joined by 3-6 thin posts in a radial ring, with a golden sand cone in the
lower chamber and optional collars/finial; 0.15-1 m tall.

Tree: bot_plate -> {bot_trim, posts -> {post_collars, top_plate -> {top_trim, top_finial}},
      bot_cup -> sand, bot_bulb -> neck -> top_bulb}.
Flush rule: plates, collars, bulbs and cups have distinct diameters at every interface; sand cone sits on
bot_plate inside bot_cup with its lower flank visible and its upper tip tucked into bot_bulb so neither
part is >95% enclosed.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, T, chance, draw, draw_int, feature_floor, fit_budget, snap
from ..parts_medieval_b import cuts, distinct, fit, palette, rz, unique_colour

KIND = "hourglass"
FAMILY = "medieval_fantasy"
BUDGETS = ("tiny", "small")
TAGS = ("array", "thin", "axisym", "open_frame", "hierarchy")

BASE = {
    "wood": "#6E4A2F",
    "metal": "#B08D57",
    "glass": "#D6E8F5",
    "sand": "#E0B963",
    "accent": "#8B3A3A",
}
WOODS = ("#6E4A2F", "#4A2E1F", "#8B5E3C", "#3A3F4B", "#52463A")
METALS = ("#B08D57", "#C9A227", "#7B828E", "#8A6E3F", "#4A4E59")
GLASSES = ("#D6E8F5", "#E4EFEA", "#EBF0F5", "#C8DFEA")
SANDS = ("#E0B963", "#D4A045", "#EAD28B", "#C87D4B")

# seg: bulbs/plates segments; post_seg: posts segments; cuts: bulb/post loopcuts; bevel: 0/1/2
LEVELS = [
    {"seg": 6, "post_seg": 4, "cuts": 0, "bevel": 0, "collars": False},
    {"seg": 8, "post_seg": 6, "cuts": 0, "bevel": 1, "collars": False},
    {"seg": 10, "post_seg": 6, "cuts": 1, "bevel": 1, "collars": False},
    {"seg": 12, "post_seg": 6, "cuts": 2, "bevel": 1, "collars": True},
    {"seg": 14, "post_seg": 8, "cuts": 3, "bevel": 2, "collars": True},
    {"seg": 16, "post_seg": 8, "cuts": 4, "bevel": 2, "collars": True},
]
START = {"tiny": 1, "small": 3}


def _params(rng, budget, preset):
    p = {}
    if preset == "hard":
        p["H"] = snap(draw(rng, preset, 0.65, 0.45, 1.00), 0.01)
    else:
        p["H"] = snap(draw(rng, preset, 0.45, 0.18, 1.00), 0.01)
    p["D_frac"] = draw(rng, preset, 0.54, 0.44, 0.66)
    p["n_posts"] = 4 if preset == "plain" else draw_int(rng, preset, 4, 3, 6)
    p["plate_style"] = "round" if (preset == "plain" or chance(rng, 0.6)) else "poly"
    p["post_rel"] = draw(rng, preset, 0.028, 0.018, 0.042)
    p["bulb_frac"] = draw(rng, preset, 0.64, 0.56, 0.72)
    p["waist_frac"] = draw(rng, preset, 0.32, 0.28, 0.40)
    p["sand_pos"] = draw(rng, preset, 0.20, 0.12, 0.32)
    p["sand_fill"] = draw(rng, preset, 0.36, 0.22, 0.50)
    p["finial"] = False if preset == "plain" else chance(rng, 0.45)

    c = palette(rng, BASE, preset, 0.08)
    if preset != "plain":
        c["wood"] = palette(rng, {"w": str(rng.choice(WOODS))}, preset, 0.06)["w"]
        c["metal"] = palette(rng, {"m": str(rng.choice(METALS))}, preset, 0.06)["m"]
        c["glass"] = palette(rng, {"g": str(rng.choice(GLASSES))}, preset, 0.04)["g"]
        c["sand"] = palette(rng, {"s": str(rng.choice(SANDS))}, preset, 0.06)["s"]
    if c["metal"] == c["wood"]:
        unique_colour(c, "metal", ["wood", "glass", "sand"], BASE["metal"])
    if c["sand"] in (c["wood"], c["glass"]):
        unique_colour(c, "sand", ["wood", "metal", "glass"], BASE["sand"])
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    H = p["H"]
    Dp = snap(max(p["D_frac"] * H, 0.10), 0.005)
    diag = float(np.linalg.norm([Dp, Dp, H]))
    jf = max(0.004, 0.001 * diag)
    sf = max(0.0065, 1.65 * jf)
    f_geom = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])

    plate_seg = lv["seg"] if p["plate_style"] == "round" else max(6, p["n_posts"] * 2)
    t_plate = snap(max(0.055 * H, 2.0 * sf), 0.002)
    t_trim = snap(min(0.015 * H, 0.55 * t_plate), 0.001, low=sf)
    h_fin = snap(max(0.055 * H, 2.0 * sf), 0.002) if p["finial"] else 0.0

    # Bottom plate (root) ------------------------------------------------------------------------------------------
    pdet = []
    pw = fit(max(sf, 0.16 * t_plate), min(Dp, t_plate), max(sf, 0.5 * f_geom))
    if lv["bevel"] and pw:
        pdet.append(("bevel", {"edges": "top_ring", "width": pw, "segments": 1}))
    bp.add(PartSpec("bot_plate", "plate", None, "wood",
                    {"type": "cyl", "segments": plate_seg, "size": [Dp, Dp, t_plate]},
                    attach="ground", details=pdet, world=np.eye(4)))

    # Bottom inner trim step (also hits `thin` on larger hourglasses when t_trim < 0.02 * diag)
    D_trim = snap(0.72 * Dp, 0.002)
    bp.add(PartSpec("bot_trim", "trim", "bot_plate", "metal",
                    {"type": "cyl", "segments": plate_seg, "size": [D_trim, D_trim, t_trim]},
                    attach="on_bot_plate", world=T(0.0, 0.0, t_plate)))

    # Top plate height
    z_bot_surf = t_plate + t_trim
    z_top_plate = snap(H - t_plate - t_trim - h_fin, 0.002)
    z_top_surf = z_top_plate + t_trim  # inner ceiling where top_bulb meets top_plate
    H_chamber = round(z_top_plate - z_bot_surf, 4)

    # Radial posts -------------------------------------------------------------------------------------------------
    n_posts = p["n_posts"]
    d_post = snap(max(p["post_rel"] * H, sf), 0.001)
    r_post = snap(0.44 * Dp, 0.002)
    z_post0 = 0.45 * t_plate
    z_post1 = z_top_plate + t_trim + 0.55 * t_plate
    post_h = round(z_post1 - z_post0, 4)
    bp.add(PartSpec("posts", "post", "bot_plate", "metal",
                    {"type": "cyl", "segments": lv["post_seg"], "size": [d_post, d_post, post_h]},
                    attach="between_plates",
                    pre=T(r_post, 0.0, z_post0),
                    arrays=[{"mode": "radial", "count": n_posts, "axis": "z", "angle": 360}],
                    world=rz(45.0 if n_posts == 4 else 0.0)))

    if lv["collars"] and budget == "small":
        d_col = snap(max(1.8 * d_post, 2.2 * sf), 0.001)
        h_col = snap(max(0.036 * H, t_trim + 0.014, 1.6 * sf), 0.001)
        bp.add(PartSpec("post_collars", "collar", "posts", "wood",
                        {"type": "cyl", "segments": lv["post_seg"], "size": [d_col, d_col, h_col]},
                        attach="around_posts",
                        pre=T(r_post, 0.0, round(t_plate - 0.003, 4)),
                        arrays=[{"mode": "radial", "count": n_posts, "axis": "z", "angle": 360}],
                        world=rz(45.0 if n_posts == 4 else 0.0)))

    # Top plate & Top trim -----------------------------------------------------------------------------------------
    tdet = []
    if lv["bevel"] and pw:
        tdet.append(("bevel", {"edges": "bottom_ring", "width": pw, "segments": 1}))
    bp.add(PartSpec("top_plate", "plate", "posts", "wood",
                    {"type": "cyl", "segments": plate_seg, "size": [Dp, Dp, t_plate]},
                    attach="on_posts_top", details=tdet, world=T(0.0, 0.0, z_top_plate + t_trim)))
    bp.add(PartSpec("top_trim", "trim", "top_plate", "metal",
                    {"type": "cyl", "segments": plate_seg, "size": [D_trim, D_trim, t_trim]},
                    attach="under_top_plate", world=T(0.0, 0.0, z_top_plate)))

    if p["finial"]:
        d_fin = snap(max(0.16 * Dp, 2.2 * sf), 0.002)
        bp.add(PartSpec("top_finial", "finial", "top_plate", "metal",
                        {"type": "cone", "segments": lv["seg"], "size": [d_fin, d_fin, h_fin]},
                        attach="on_top_plate", world=T(0.0, 0.0, z_top_plate + t_trim + t_plate)))

    # Glass bulbs + Waist neck + Sand band (continuous stacked frustum outline) -----------------------------------
    D_bulb = snap(min(p["bulb_frac"] * Dp, D_trim - 0.012, 2.0 * (r_post - d_post - 0.015)), 0.002, low=4.0 * sf)
    D_neck = snap(max(p["waist_frac"] * D_bulb, 0.28 * D_bulb, 2.2 * sf), 0.002)
    D_bulb = max(D_bulb, snap(D_neck * 1.35, 0.002))
    z_neck = z_bot_surf + 0.5 * H_chamber
    h_half = 0.5 * H_chamber

    min_t = min(0.24, (1.6 * sf) / max(h_half, 1e-4))
    t1 = max(min_t, min(p["sand_pos"], 1.0 - 2.0 * min_t))
    t2 = max(t1 + min_t, min(t1 + p["sand_fill"], 1.0 - min_t))
    z1 = round(z_bot_surf + t1 * h_half, 4)
    z2 = round(z_bot_surf + t2 * h_half, 4)
    h_cup = round(z1 - z_bot_surf, 4)
    h_band = round(z2 - z1, 4)
    h_funnel = round(z_neck - z2, 4)

    def _d_at(z):
        u = (z - z_bot_surf) / max(h_half, 1e-6)
        return round(D_bulb + u * (D_neck - D_bulb), 4)

    D1 = _d_at(z1)
    D2 = _d_at(z2)

    bp.add(PartSpec("bot_cup", "bulb", "bot_trim", "glass",
                    {"type": "cyl", "segments": lv["seg"], "size": [D_bulb, D_bulb, h_cup]},
                    attach="on_bot_trim",
                    details=[("taper", {"axis": "z", "factor": round(D1 / D_bulb, 4)})],
                    world=T(0.0, 0.0, z_bot_surf)))

    bp.add(PartSpec("sand", "sand", "bot_cup", "sand",
                    {"type": "cyl", "segments": lv["seg"], "size": [D1, D1, h_band]},
                    attach="stacked_on_bot_cup",
                    details=[("taper", {"axis": "z", "factor": round(D2 / D1, 4)})],
                    world=T(0.0, 0.0, z1)))

    bf_det = [("taper", {"axis": "z", "factor": round(D_neck / D2, 4)})]
    if h_funnel >= 3.0 * sf:
        bf_det += cuts("z", min(lv["cuts"], 2), 0.25, 0.75)
    bp.add(PartSpec("bot_bulb", "bulb", "sand", "glass",
                    {"type": "cyl", "segments": lv["seg"], "size": [D2, D2, h_funnel]},
                    attach="stacked_on_sand", details=bf_det, world=T(0.0, 0.0, z2)))

    # Neck collar ring (also helps hit `thin` when h_neck < 0.02 * diag)
    D_ring = snap(max(1.38 * D_neck, D_neck + 0.012, 2.5 * sf), 0.002)
    h_neck = snap(min(0.016 * H, max(0.045 * H_chamber, sf)), 0.001, low=sf)
    bp.add(PartSpec("neck", "neck", "bot_bulb", "metal",
                    {"type": "cyl", "segments": lv["seg"], "size": [D_ring, D_ring, h_neck]},
                    attach="at_waist", world=T(0.0, 0.0, round(z_neck - 0.5 * h_neck, 4))))

    # Top bulb (inverted funnel widening smoothly from neck up to top_trim)
    tf_top = min(3.8, round(D_bulb / D_neck, 4))
    tb_det = [("taper", {"axis": "z", "factor": tf_top})]
    tb_det += cuts("z", min(lv["cuts"], 3), 0.2, 0.8)
    bp.add(PartSpec("top_bulb", "bulb", "neck", "glass",
                    {"type": "cyl", "segments": lv["seg"], "size": [D_neck, D_neck, round(h_half, 4)]},
                    attach="above_neck", details=tb_det, world=T(0.0, 0.0, z_neck)))

    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
