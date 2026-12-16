"""mushroom_cluster (nature): 1-7 mushrooms (stem + dome / cone / flat cap, optional ring skirt, gills and cap
spots), varied heights, side ones leaning 10-40 deg from a shared mossy base; 0.12-3.0 m (giant fantasy allowed).

Tree:
- lone mushroom (n == 1): stem_0 (root) -> cap_0 -> gills_0 / spots_0; stem_0 -> skirt_0
- cluster (n >= 2): base (root mossy mound) -> stem_i -> cap_i -> gills_i / spots_i; stem_i -> skirt_i

Contact & flush: every stem starts sunk inside the base mound (or cap starts sunk inside stem top), gills sit
under the cap with bottom offset (never coplanar with cap bottom), spots sit on the upper cap slope.
"""
import numpy as np

from ..grammar import (Blueprint, GenError, PartSpec, R, T, chance, draw, feature_floor, fit_budget,
                       jitter_colour, snap, snap_angle)
from ..parts_nature_b import dmin, ensure_min_colours, lean_dir, limb_pose, loopcuts

KIND = "mushroom_cluster"
FAMILY = "nature"
BUDGETS = ("tiny", "small")
TAGS = ("axisym", "tilted", "hierarchy")

THEMES = {
    "amanita": {"stem": "#ECE4D4", "cap": "#C83B2B", "cap2": "#A82C20", "gills": "#DDD0B8",
                "spot": "#F5F0E6", "moss": "#4E7834"},
    "bolete": {"stem": "#DEC9A4", "cap": "#8A5634", "cap2": "#6E4226", "gills": "#C8B282",
               "spot": "#E8D8B8", "moss": "#567C3A"},
    "chanterelle": {"stem": "#E6A832", "cap": "#F0B83C", "cap2": "#D89428", "gills": "#F4CA64",
                    "spot": "#FAE098", "moss": "#486E34"},
    "fantasy_violet": {"stem": "#D8D0E4", "cap": "#7E4EA8", "cap2": "#5D3682", "gills": "#B89CD4",
                       "spot": "#7CF0D8", "moss": "#386858"},
    "fantasy_teal": {"stem": "#D0E6DC", "cap": "#2E8C84", "cap2": "#226B64", "gills": "#9ED4C8",
                     "spot": "#F6E27A", "moss": "#467042"},
}
THEME_NAMES = ("amanita", "bolete", "chanterelle", "fantasy_violet", "fantasy_teal")

LEVELS = [
    {"seg": 5, "cap_seg": 6, "cap_rings": 3, "cuts": 0, "base_sub": 1, "spot_seg": 5, "bevel": False},
    {"seg": 6, "cap_seg": 7, "cap_rings": 3, "cuts": 0, "base_sub": 1, "spot_seg": 5, "bevel": False},
    {"seg": 6, "cap_seg": 8, "cap_rings": 4, "cuts": 1, "base_sub": 1, "spot_seg": 6, "bevel": False},
    {"seg": 8, "cap_seg": 10, "cap_rings": 4, "cuts": 1, "base_sub": 1, "spot_seg": 6, "bevel": True},
    {"seg": 8, "cap_seg": 10, "cap_rings": 5, "cuts": 2, "base_sub": 1, "spot_seg": 6, "bevel": True},
    {"seg": 10, "cap_seg": 12, "cap_rings": 6, "cuts": 2, "base_sub": 2, "spot_seg": 7, "bevel": True},
    {"seg": 10, "cap_seg": 14, "cap_rings": 7, "cuts": 3, "base_sub": 2, "spot_seg": 8, "bevel": True},
    {"seg": 12, "cap_seg": 16, "cap_rings": 8, "cuts": 4, "base_sub": 2, "spot_seg": 8, "bevel": True},
    {"seg": 14, "cap_seg": 16, "cap_rings": 9, "cuts": 5, "base_sub": 2, "spot_seg": 10, "bevel": True},
    {"seg": 16, "cap_seg": 16, "cap_rings": 10, "cuts": 7, "base_sub": 2, "spot_seg": 12, "bevel": True},
    {"seg": 16, "cap_seg": 16, "cap_rings": 12, "cuts": 10, "base_sub": 2, "spot_seg": 14, "bevel": True},
]
START = {"tiny": 2, "small": 5}
MAX_PARTS = {"tiny": 12, "small": 24}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    max_n = 5 if budget == "tiny" else 7
    if plain:
        p["n"] = 1 if chance(rng, 0.35) else int(rng.integers(3, min(5, max_n) + 1))
    else:
        p_single = 0.32 if preset == "hard" else 0.25
        p["n"] = 1 if chance(rng, p_single) else int(rng.integers(2, max_n + 1))

    # 0.12-0.6 m normal, up to 3.0 m giant fantasy
    giant = (not plain) and chance(rng, 0.35)
    if giant:
        p["H"] = snap(draw(rng, preset, 1.4, 0.7, 3.0), 0.01)
    else:
        p["H"] = snap(draw(rng, preset, 0.32, 0.15, 0.65), 0.005)

    p["cap_style"] = "dome" if plain else ("dome", "cone", "flat")[int(rng.integers(0, 3))]
    p["cap_ratio"] = draw(rng, preset, 0.68, 0.45, 0.95)       # main cap diameter / main height
    p["cap_h_ratio"] = draw(rng, preset, 0.52, 0.32, 0.75)     # cap height / cap diameter
    p["stem_d"] = draw(rng, preset, 0.20, 0.13, 0.32)          # main stem diameter / main cap diameter
    p["stem_taper"] = round(draw(rng, preset, 0.78, 0.55, 1.25), 3)

    p["main_tilt"] = 0.0 if p["n"] == 1 or plain else float(rng.uniform(0.0, 9.0))
    p["main_az"] = float(rng.uniform(0, 360))
    p["phase"] = float(rng.uniform(0, 360))

    # side mushrooms
    p["side_h"] = sorted([float(rng.uniform(0.45, 0.85)) if plain else float(rng.uniform(0.32, 0.88))
                          for _ in range(7)], reverse=True)
    p["side_tilt"] = [float(rng.uniform(14, 28)) if plain else float(rng.uniform(10, 40)) for _ in range(7)]
    p["side_az_jit"] = [float(rng.uniform(-12, 12)) if plain else float(rng.uniform(-22, 22)) for _ in range(7)]
    p["side_cap_scale"] = [float(rng.uniform(0.72, 1.05)) for _ in range(7)]
    p["side_styles"] = [p["cap_style"] if (plain or chance(rng, 0.75))
                        else ("dome", "cone", "flat")[int(rng.integers(0, 3))] for _ in range(7)]

    p["gills"] = True if p["n"] == 1 else chance(rng, 0.75 if preset == "hard" else 0.55)
    p["skirt"] = (not plain) and chance(rng, 0.50 if preset == "hard" else 0.35)
    p["spots"] = (p["cap_style"] == "dome") and (chance(rng, 0.7) if preset == "hard"
                                                 else (not plain and chance(rng, 0.45)))
    p["n_spots"] = int(rng.integers(5, 8))
    p["spot_phase"] = snap_angle(float(rng.uniform(0, 360)))

    theme = "amanita" if plain else THEME_NAMES[int(rng.integers(0, len(THEME_NAMES)))]
    jit = 0.0 if plain else 0.08
    p["colours"] = {k: jitter_colour(rng, v, jit) for k, v in THEMES[theme].items()}
    return p


def _cap_prim_and_details(style, d, h, lv, f):
    d = snap(max(d, dmin(lv["cap_seg"], f / 2.5)), 0.005)
    h = snap(max(h, 3.0 * f), 0.005)
    if style == "dome":
        # full height of uvsphere: cap visible dome is top ~65%, bottom rounded
        return {"type": "uvsphere", "segments": lv["cap_seg"], "rings": lv["cap_rings"], "size": [d, d, h]}, []
    if style == "cone":
        det = loopcuts(min(lv["cuts"], 3), 0.15, 0.85, "z")
        return {"type": "cone", "segments": lv["cap_seg"], "size": [d, d, h]}, det
    # flat / upturned cap: wide thin tapered cylinder with bevelled top ring
    top_f = 0.78 if not lv["bevel"] else 0.74
    det = [("taper", {"axis": "z", "factor": top_f})] + loopcuts(min(lv["cuts"], 2), 0.25, 0.75, "z")
    if lv["bevel"]:
        bw = round(max(0.005, min(0.18 * h, 0.10 * d)), 4)
        if bw >= f / 2.0:
            det.append(("bevel", {"edges": "top_ring", "width": bw, "segments": 1}))
    return {"type": "cyl", "segments": lv["cap_seg"], "size": [d, d, snap(max(0.42 * h, 2.5 * f), 0.005)]}, det


def _blueprint(p, budget, lv):
    H = p["H"]
    n = p["n"]
    diag = float(np.linalg.norm([H, H, H]))
    f = feature_floor(diag)
    feat = f / 3.0
    bp = Blueprint(KIND, budget, p["colours"])
    max_p = MAX_PARTS[budget]
    used = 0

    cap_d0 = snap(max(p["cap_ratio"] * H, dmin(lv["cap_seg"], feat) * 1.4), 0.005)
    stem_d0 = snap(max(p["stem_d"] * cap_d0, dmin(lv["seg"], feat) * 1.25), 0.005)

    if n >= 2:
        # compact mossy earth cushion holding the cluster together (not a flat coaster)
        base_r = snap(max(0.22 * H, 1.35 * stem_d0), 0.005)
        base_h = snap(max(0.14 * H, 3.2 * f), 0.005)
        b_yaw = snap_angle(p["phase"])
        bp.add(PartSpec("base", "mound", None, "moss",
                        {"type": "icosphere", "subdiv": lv["base_sub"],
                         "size": [2 * base_r, snap(1.65 * base_r, 0.005), base_h]},
                        attach="ground", world=R(0, 0, b_yaw)))
        used += 1
        base_parent = "base"
    else:
        base_r = stem_d0 * 0.6
        base_h = 0.0
        base_parent = None

    mushrooms = []  # (idx, stem_name, cap_name, base_pt, dir, stem_h, stem_d, cap_d, cap_h, style, cap_top_z_local)
    placed_caps = []  # (centre_3d, radius)

    for i in range(n):
        if i == 0:
            hi = H
            tilt = p["main_tilt"]
            az = p["main_az"]
            style = p["cap_style"]
            cap_d = cap_d0
            stem_d = stem_d0
            base_pt = np.array([0.0, 0.0, 0.52 * base_h if n >= 2 else 0.0])
        else:
            if used + 2 > max_p:
                break
            scale = p["side_h"][i - 1]
            hi = snap(max(scale * H, 0.42 * H, 5.5 * f), 0.005)
            tilt = p["side_tilt"][i - 1]
            az = p["phase"] + (i - 1) * 360.0 / max(n - 1, 1) + p["side_az_jit"][i - 1]
            style = p["side_styles"][i - 1]
            cap_d = snap(max(p["cap_ratio"] * hi * p["side_cap_scale"][i - 1], dmin(lv["cap_seg"], feat) * 1.3), 0.005)
            stem_d = snap(max(p["stem_d"] * cap_d, dmin(lv["seg"], feat) * 1.15), 0.005)
            r_off = min(0.48 * base_r, 0.25 * stem_d0 + 0.30 * stem_d * i / max(n - 1, 1))
            a = np.radians(az)
            base_pt = np.array([r_off * np.cos(a), r_off * np.sin(a), 0.56 * base_h])

        d_vec = lean_dir(tilt, az)
        cap_h = snap(max(p["cap_h_ratio"] * cap_d, 3.0 * f), 0.005)
        cap_prim, cap_det = _cap_prim_and_details(style, cap_d, cap_h, lv, f)
        actual_cap_h = cap_prim["size"][2]
        stem_h = snap(max(hi - 0.65 * actual_cap_h, 4.0 * f, 1.8 * stem_d), 0.005)

        # push outward slightly if this cap would intersect an existing cap
        if i > 0:
            for extra_tilt in (0.0, 6.0, 12.0, -6.0):
                t_try = min(max(tilt + extra_tilt, 10.0), 40.0)
                d_try = lean_dir(t_try, az)
                cap_c = base_pt + d_try * (stem_h + 0.15 * actual_cap_h)
                if cap_c[2] - 0.55 * actual_cap_h < 0.14 * H:
                    continue
                if all(float(np.linalg.norm(cap_c - oc)) >= 0.96 * (0.5 * cap_d + ocr)
                       for oc, ocr in placed_caps):
                    d_vec = d_try
                    break
            else:
                if i > 1:
                    continue

        sink = min(0.28 * base_h, 0.18 * stem_h) if n >= 2 else 0.0
        stem_len = snap(stem_h + sink, 0.005)
        stem_det = [("taper", {"axis": "z", "factor": p["stem_taper"]})]
        stem_det += loopcuts(lv["cuts"], 0.18 if n >= 2 else 0.08, 0.85)
        sname = f"stem_{i}"
        s_world = limb_pose(base_pt, d_vec, sink) if (i > 0 or tilt > 0.01 or sink > 0) else np.eye(4)
        bp.add(PartSpec(sname, "stem", base_parent if i > 0 else base_parent, "stem",
                        {"type": "cyl", "segments": lv["seg"], "size": [stem_d, stem_d, stem_len]},
                        attach="ground" if (i == 0 and n == 1) else "in_base",
                        details=stem_det, world=s_world))
        used += 1

        # cap sits on top of the stem, burying the very tip of the stem (<= 20 % of cap height)
        top_pt = base_pt + d_vec * stem_h
        cap_sink = min(0.24 * actual_cap_h, 0.15 * stem_h)
        cap_pose = limb_pose(top_pt, d_vec, cap_sink, spin=snap_angle(az))
        cname = f"cap_{i}"
        cap_col = "cap" if (i % 2 == 0 or n == 1) else "cap2"
        bp.add(PartSpec(cname, "cap", sname, cap_col, cap_prim,
                        attach="on_stem_top", details=cap_det, world=cap_pose))
        used += 1

        cap_centre = top_pt + d_vec * (0.5 * actual_cap_h - cap_sink)
        placed_caps.append((cap_centre, 0.5 * cap_d))
        mushrooms.append((i, sname, cname, base_pt, d_vec, stem_h, stem_d, cap_d, actual_cap_h, style, cap_pose,
                          cap_sink))

    # optional details respecting MAX_PARTS
    for idx, sname, cname, base_pt, d_vec, stem_h, stem_d, cap_d, actual_cap_h, style, cap_pose, cap_sink in mushrooms:
        if p["gills"] and used < max_p and (idx == 0 or (budget == "small" and idx <= 2)):
            g_scale = 0.58 if style == "dome" else 0.78
            g_d = snap(max(g_scale * cap_d, 1.32 * stem_d * p["stem_taper"], dmin(lv["cap_seg"], feat)), 0.005)
            g_h = snap(max((0.14 if style == "dome" else 0.20) * actual_cap_h, 2.5 * f), 0.005)
            # tuck neatly under the cap with bottom offset so no faces are coplanar
            g_pose = cap_pose @ T(0, 0, -0.45 * g_h if style != "dome" else 0.04 * actual_cap_h - 0.45 * g_h)
            bp.add(PartSpec(f"gills_{idx}", "gills", cname, "gills",
                            {"type": "cyl", "segments": lv["cap_seg"], "size": [g_d, g_d, g_h]},
                            attach="under_cap",
                            details=[("taper", {"axis": "z", "factor": 1.10})],
                            world=g_pose))
            used += 1

    for idx, sname, cname, base_pt, d_vec, stem_h, stem_d, cap_d, actual_cap_h, style, cap_pose, cap_sink in mushrooms:
        if p["skirt"] and used < max_p and (idx == 0 or (budget == "small" and idx == 1)):
            r_stem_at = stem_d * (1.0 + (p["stem_taper"] - 1.0) * 0.72)
            sk_d = snap(max(1.85 * r_stem_at, dmin(lv["seg"], feat)), 0.005)
            sk_h = snap(max(0.14 * stem_h, 3.0 * f), 0.005)
            sk_pt = base_pt + d_vec * (0.72 * stem_h)
            bp.add(PartSpec(f"skirt_{idx}", "skirt", sname, "gills",
                            {"type": "cone", "segments": lv["seg"], "size": [sk_d, sk_d, sk_h]},
                            attach="around_stem",
                            world=limb_pose(sk_pt, d_vec, 0.35 * sk_h)))
            used += 1

    # spots on dome caps (radial array on main cap -> radial_array + pre_xform + small_colour)
    for idx, sname, cname, base_pt, d_vec, stem_h, stem_d, cap_d, actual_cap_h, style, cap_pose, cap_sink in mushrooms:
        if p["spots"] and style == "dome" and used < max_p and idx == 0:
            sp_d = snap(max(0.14 * cap_d, dmin(lv["spot_seg"], feat)), 0.005)
            sp_h = snap(max(0.45 * sp_d, 2.2 * f), 0.005)
            m = p["n_spots"]
            # ensure spots don't overlap each other in the ring
            r_ring = 0.32 * cap_d
            if sp_d < 1.3 * r_ring * np.sin(np.pi / m):
                # place spot at (r_ring, 0, z_ring) on the upper hemisphere of the dome
                z_ring = 0.5 * actual_cap_h + 0.5 * actual_cap_h * np.sqrt(max(0.1, 1.0 - (2 * r_ring / cap_d) ** 2))
                slope = float(np.degrees(np.arctan2(2 * r_ring / cap_d,
                                                    np.sqrt(max(0.1, 1.0 - (2 * r_ring / cap_d) ** 2)))))
                pre = T(r_ring, 0.0, z_ring) @ R(0, slope, 0) @ T(0, 0, -0.42 * sp_h)
                bp.add(PartSpec("spots_0", "spot", cname, "spot",
                                {"type": "cyl", "segments": lv["spot_seg"], "size": [sp_d, sp_d, sp_h]},
                                attach="on_cap_ring", pre=pre,
                                arrays=[{"mode": "radial", "count": m, "axis": "z", "angle": 360}],
                                world=cap_pose @ R(0, 0, p["spot_phase"])))
                used += 1
            break

    ensure_min_colours(bp, ("cap", "stem", "gills", "cap2", "moss", "spot"))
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
