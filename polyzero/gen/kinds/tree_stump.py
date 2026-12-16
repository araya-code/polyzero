"""tree_stump (nature): short cut trunk with concentric top rings (inset + extrude), 3-7 roots in a radial ring
sloping 20-50 deg into the ground, optional axe stuck in the top or moss lumps; 0.4-1.5 m wide.

Tree: trunk (root) -> cut_top (inset rings) -> heartwood; trunk -> roots (radial array);
cut_top -> axe_head -> axe_handle (depth 3); trunk -> moss_i (slid onto trunk/root shoulder).

Contact & flush: cut_top is stacked/sunk onto trunk top (opposite normals, protruding rim); roots start inside
the lower trunk spaced apart by r_in * sin(pi / m) so radial copies never overlap and tips reach ground; axe
blade embeds into cut_top; moss slides into trunk via Shape/slide.
"""
import numpy as np

from ..grammar import (Blueprint, GenError, PartSpec, R, T, chance, draw, feature_floor, fit_budget,
                       jitter_colour, snap, snap_angle)
from ..parts_nature_b import Shape, dmin, ensure_min_colours, lean_dir, limb_pose, loopcuts, slide

KIND = "tree_stump"
FAMILY = "nature"
BUDGETS = ("tiny", "small")
TAGS = ("array", "tilted", "axisym", "hierarchy")

THEMES = {
    "oak": {"bark": "#5E432D", "bark2": "#4A3422", "wood": "#D4B483", "heart": "#AE8553",
            "moss": "#4E7D34", "steel": "#636B75", "handle": "#C4955A"},
    "birch": {"bark": "#D9D4C8", "bark2": "#4A4640", "wood": "#E5CFA2", "heart": "#C2A16B",
              "moss": "#5A8A3C", "steel": "#5C646E", "handle": "#B8844C"},
    "redwood": {"bark": "#733A28", "bark2": "#592A1C", "wood": "#D2A274", "heart": "#A66A46",
                "moss": "#467536", "steel": "#68707A", "handle": "#CCA06B"},
}
THEME_NAMES = ("oak", "birch", "redwood")

LEVELS = [
    {"seg": 6, "rseg": 5, "cuts": 0, "rcuts": 0, "moss": ("uv", 5, 3), "bseg": 1, "heart": False},
    {"seg": 8, "rseg": 5, "cuts": 1, "rcuts": 0, "moss": ("uv", 6, 3), "bseg": 1, "heart": False},
    {"seg": 8, "rseg": 6, "cuts": 1, "rcuts": 1, "moss": ("uv", 6, 4), "bseg": 1, "heart": True},
    {"seg": 10, "rseg": 6, "cuts": 2, "rcuts": 1, "moss": ("ico", 1), "bseg": 1, "heart": True},
    {"seg": 10, "rseg": 7, "cuts": 2, "rcuts": 1, "moss": ("ico", 1), "bseg": 1, "heart": True},
    {"seg": 12, "rseg": 8, "cuts": 3, "rcuts": 2, "moss": ("ico", 1), "bseg": 2, "heart": True},
    {"seg": 14, "rseg": 8, "cuts": 4, "rcuts": 2, "moss": ("ico", 2), "bseg": 2, "heart": True},
    {"seg": 14, "rseg": 10, "cuts": 5, "rcuts": 3, "moss": ("ico", 2), "bseg": 2, "heart": True},
    {"seg": 16, "rseg": 10, "cuts": 6, "rcuts": 4, "moss": ("ico", 2), "bseg": 2, "heart": True},
    {"seg": 16, "rseg": 12, "cuts": 8, "rcuts": 5, "moss": ("ico", 2), "bseg": 2, "heart": True},
    {"seg": 16, "rseg": 14, "cuts": 11, "rcuts": 7, "moss": ("ico", 2), "bseg": 2, "heart": True},
]
START = {"tiny": 2, "small": 5}
MAX_PARTS = {"tiny": 12, "small": 24}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    p["W"] = snap(draw(rng, preset, 0.85, 0.42, 1.50), 0.01)
    p["td_ratio"] = draw(rng, preset, 0.50, 0.40, 0.60)          # trunk base diameter / W
    p["h_ratio"] = draw(rng, preset, 0.46, 0.34, 0.64)           # short cut trunk height / W
    p["taper"] = round(draw(rng, preset, 0.68, 0.55, 0.82), 3)
    # ~25 % clean radial-buttress stump (6-7 compact roots, no axe/asymmetric moss -> axisym)
    clean_rad = (not plain) and chance(rng, 0.28)
    p["n_roots"] = 4 if plain else (int(rng.integers(6, 8)) if clean_rad else int(rng.integers(3, 8)))
    p["root_slope"] = draw(rng, preset, 30.0, 20.0, 44.0)        # degrees below horizontal
    p["root_reach"] = float(rng.uniform(0.66, 0.76)) if clean_rad else draw(rng, preset, 0.84, 0.72, 1.02)
    p["root_d"] = draw(rng, preset, 0.34, 0.25, 0.44)            # root diameter / trunk base diameter
    p["root_taper"] = round(draw(rng, preset, 0.55, 0.44, 0.72), 3)
    p["phase"] = snap_angle(float(rng.uniform(0, 360)))
    p["dark_roots"] = (not plain) and chance(rng, 0.45)

    p["axe"] = (not plain) and (not clean_rad) and chance(rng, 0.55 if preset == "hard" else 0.45)
    p["axe_az"] = float(rng.uniform(0, 360))
    p["axe_tilt"] = float(rng.uniform(18, 36))
    p["axe_off"] = (float(rng.uniform(-0.14, 0.14)), float(rng.uniform(-0.14, 0.14)))

    if plain:
        p["n_moss"] = 0 if chance(rng, 0.3) else 1
    elif clean_rad:
        p["n_moss"] = 0
    else:
        p["n_moss"] = int(rng.integers(1, 3)) if chance(rng, 0.65 if preset == "hard" else 0.55) else 0
    if p["axe"] and p["n_moss"] > 1:
        p["n_moss"] = 1
    p["moss_az"] = [float(rng.uniform(0, 360)) for _ in range(3)]
    p["moss_z"] = [float(rng.uniform(0.30, 0.65)) for _ in range(3)]
    p["moss_size"] = [float(rng.uniform(0.28, 0.44)) for _ in range(3)]
    p["moss_rot"] = [snap_angle(float(rng.uniform(0, 360))) for _ in range(3)]

    theme = "oak" if plain else THEME_NAMES[int(rng.integers(0, len(THEME_NAMES)))]
    jit = 0.0 if plain else 0.08
    p["colours"] = {k: jitter_colour(rng, v, jit) for k, v in THEMES[theme].items()}
    return p


def _blueprint(p, budget, lv):
    W = p["W"]
    td = snap(max(p["td_ratio"] * W, 0.20), 0.005)
    th = snap(max(p["h_ratio"] * W, 0.18), 0.005)
    diag = float(np.linalg.norm([W, W, th]))
    f = feature_floor(diag)
    feat = f / 3.0
    bp = Blueprint(KIND, budget, p["colours"])
    max_p = MAX_PARTS[budget]
    used = 0

    td = snap(max(td, dmin(lv["seg"], feat) * 1.8), 0.005)
    top_d = snap(max(td * p["taper"], dmin(lv["seg"], feat) * 1.4), 0.005)
    t_factor = round(top_d / td, 3)

    trunk_det = [("taper", {"axis": "z", "factor": t_factor})]
    trunk_det += loopcuts(lv["cuts"], 0.15, 0.85)
    trunk_prim = {"type": "cyl", "segments": lv["seg"], "size": [td, td, th]}
    trunk_shape = Shape(trunk_prim, trunk_det)
    trunk_body = trunk_shape.at(np.eye(4))
    bp.add(PartSpec("trunk", "trunk", None, "bark", trunk_prim,
                    attach="ground", details=trunk_det, world=np.eye(4)))
    used += 1

    # cut top wood face with inset concentric rings + slight stepped inner core
    cut_d = snap(max(0.84 * top_d, dmin(lv["seg"], feat)), 0.005)
    cut_h = snap(max(0.05 * th, 3.0 * f), 0.004)
    w_in = round(max(0.11 * cut_d, 2.2 * f), 4)
    step_d = round(max(0.015 * th, 2.0 * f), 4)
    cut_det = [("inset", {"faces": "top", "width": w_in}),
               ("extrude", {"faces": "top", "distance": step_d, "inset": round(max(0.06 * cut_d, 1.5 * f), 4)})]
    z_cut = th - 0.35 * cut_h
    cut_prim = {"type": "cyl", "segments": lv["seg"], "size": [cut_d, cut_d, cut_h]}
    bp.add(PartSpec("cut_top", "cut_top", "trunk", "wood", cut_prim,
                    attach="on_trunk_top", details=cut_det, world=T(0, 0, z_cut)))
    used += 1

    z_top_surface = z_cut + cut_h + step_d
    if lv["heart"] and used < max_p:
        hd = snap(max(0.42 * cut_d, dmin(lv["seg"], feat)), 0.005)
        hh = snap(max(0.03 * th, 2.2 * f), 0.004)
        bp.add(PartSpec("heartwood", "heartwood", "cut_top", "heart",
                        {"type": "cyl", "segments": lv["seg"], "size": [hd, hd, hh]},
                        attach="centre_ring", world=T(0, 0, z_top_surface - 0.35 * hh)))
        used += 1
        z_top_surface = z_top_surface + 0.65 * hh

    # 3-7 radial roots sloping 20-50 deg down to the ground, sturdy chamfered cylinders
    m = p["n_roots"]
    alpha = np.radians(p["root_slope"])
    r_tip = p["root_reach"] * td
    r_in = 0.35 * td
    z_r = min(max((r_tip - r_in) * np.tan(alpha) + 0.08 * td, 0.24 * th), 0.58 * th)
    r_at_z = 0.5 * td * (1.0 + (t_factor - 1.0) * (z_r / th))
    r_in = 0.68 * r_at_z
    sin_m = float(np.sin(np.pi / m))
    rd_cap = 1.38 * r_in * sin_m
    rd_min = dmin(lv["rseg"], feat)
    rd = snap(max(min(p["root_d"] * td, rd_cap), min(rd_min * 1.15, rd_cap)), 0.005)
    tip_clear = 0.5 * rd * p["root_taper"] * np.cos(alpha) + 0.004  # the thin tip reaches the ground
    L_r = snap(max((z_r - tip_clear) / max(np.sin(alpha), 0.15), (r_tip - r_in) / max(np.cos(alpha), 0.2), 1.6 * rd), 0.005)
    L_max = (z_r - tip_clear) / max(np.sin(alpha), 0.15)
    L_r = snap(max(min(L_r, L_max), 1.4 * rd), 0.005)
    tilt_deg = 90.0 + p["root_slope"]
    pre_root = T(r_in, 0.0, z_r) @ R(0, tilt_deg, 0)
    bw_r = round(max(0.005, min(0.18 * rd * p["root_taper"], 0.15 * L_r)), 4)
    root_det = [("taper", {"axis": "z", "factor": p["root_taper"]})]
    root_det += [("bevel", {"edges": "all", "width": bw_r, "segments": 1})] if (lv["cuts"] >= 1 and bw_r >= 2.2 * feat) else []
    bp.add(PartSpec("roots", "roots", "trunk", "bark2" if p["dark_roots"] else "bark",
                    {"type": "cyl", "segments": lv["rseg"], "size": [rd, rd, L_r]},
                    attach="around_base", pre=pre_root, details=root_det,
                    arrays=[{"mode": "radial", "count": m, "axis": "z", "angle": 360}],
                    world=R(0, 0, p["phase"])))
    used += 1

    # optional axe stuck into the top (chunky game-prop proportions)
    if p["axe"] and used + 2 <= max_p:
        ax_w = snap(max(0.46 * cut_d, 5.0 * f), 0.005)      # head length (edge to poll)
        ax_t = snap(max(0.16 * cut_d, 4.0 * f), 0.005)      # head thickness
        ax_h = snap(max(0.38 * th, 4.5 * f), 0.005)         # blade height
        ox, oy = p["axe_off"]
        hit_pt = np.array([ox * 0.7 * cut_d, oy * 0.7 * cut_d, z_top_surface])
        # blade rotated about Z by axe_az, tilted by axe_tilt so sharp edge sinks into the wood
        head_rot = R(0, 0, snap_angle(p["axe_az"])) @ R(0, p["axe_tilt"], 0)
        head_pose = T(*(hit_pt - head_rot[:3, 2] * (0.42 * ax_h))) @ head_rot
        bw = round(max(0.004, min(0.18 * ax_t, 0.12 * ax_h)), 4)
        head_det = [("taper", {"axis": "z", "factor": 0.62}),
                    ("bevel", {"edges": "top_ring", "width": bw, "segments": 1})]
        bp.add(PartSpec("axe_head", "axe_head", "cut_top", "steel",
                        {"type": "box", "size": [ax_w, ax_t, ax_h]},
                        attach="embedded_in_top", details=head_det, world=head_pose))
        used += 1

        # wooden handle passing through the poll end of axe_head
        hw = snap(max(0.68 * ax_t, 3.5 * f), 0.004)
        hl = snap(max(0.85 * th, 0.55 * W, 6.0 * f), 0.005)
        handle_dir = head_rot[:3, 0]   # along +X of head (away from blade edge, rising out of stump)
        if handle_dir[2] < 0.25:
            handle_dir = -head_rot[:3, 0]
            if handle_dir[2] < 0.25:
                handle_dir = lean_dir(35.0, p["axe_az"])
        socket_pt = (head_pose @ np.array([0.0, 0.0, 0.72 * ax_h, 1.0]))[:3]
        h_pose = limb_pose(socket_pt, handle_dir, 0.18 * ax_w)
        h_bw = round(max(0.004, 0.18 * hw), 4)
        bp.add(PartSpec("axe_handle", "axe_handle", "axe_head", "handle",
                        {"type": "box", "size": [hw, snap(1.35 * hw, 0.004), hl]},
                        attach="in_axe_socket",
                        details=[("taper", {"axis": "z", "factor": 1.22}),
                                 ("bevel", {"edges": "top_ring", "width": h_bw, "segments": 1})],
                        world=h_pose))
        used += 1

    # optional moss lumps slid onto the trunk shoulder
    moss_bodies = []
    for k in range(p["n_moss"]):
        if used >= max_p:
            break
        ms = snap(max(p["moss_size"][k] * td, 4.0 * f), 0.005)
        mh = snap(max(0.55 * ms, 3.0 * f), 0.005)
        spec = lv["moss"]
        if spec[0] == "uv":
            mprim = {"type": "uvsphere", "segments": spec[1], "rings": spec[2],
                     "size": [ms, snap(0.88 * ms, 0.005), mh]}
        else:
            mprim = {"type": "icosphere", "subdiv": spec[1], "size": [ms, snap(0.88 * ms, 0.005), mh]}
        mshape = Shape(mprim)
        az = np.radians(p["moss_az"][k])
        d = np.array([np.cos(az), np.sin(az), 0.0])
        z_m = max(p["moss_z"][k] * th, 0.55 * mh + 0.01)
        start = np.array([0.0, 0.0, z_m]) + d * (td + ms)
        rot = R(0, 0, p["moss_rot"][k])
        res = slide(mshape, rot, start, -d, trunk_body, 0.32 * ms, td + ms,
                    others=moss_bodies, max_other=0.25 * ms)
        if res is None:
            continue
        bp.add(PartSpec(f"moss_{k}", "moss", "trunk", "moss", mprim,
                        attach="on_trunk_side", world=res[1].pose))
        moss_bodies.append(res[1])
        used += 1

    ensure_min_colours(bp, ("bark", "wood", "heart", "moss", "steel", "handle", "bark2"))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    err = None
    for _ in range(4):
        p = _params(rng, budget, preset)
        try:
            prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
            return prog, bp
        except GenError as e:
            err = e
    raise err
