"""flower_plant (nature): 1-5 thin stems with broad leaves (paired via mirror_op or radial), each topped by a
flower head of 5-12 oval petals in a radial ring tilted 15-60 deg around a central disc; 0.25-1.20 m tall.

Tree:
- single (n == 1): stem_0 (root) -> centre_0 -> petals_0 (radial array, depth 2); stem_0 -> leaves_0 (mirror_op / radial).
- cluster (n >= 2): base (soil mound, root) -> stem_i -> centre_i -> petals_i; stem_i -> leaves_i.

Contact & flush: stems start sunk inside base; leaves start inside stem; centre sits on stem tip; petals start
inside centre rim and stay spaced within 2 * r(u) * sin(pi / m) so radial petals never self-intersect.
"""
import numpy as np

from ..grammar import (Blueprint, GenError, PartSpec, R, T, chance, draw, feature_floor, fit_budget,
                       jitter_colour, snap, snap_angle)
from ..parts_nature_b import dmin, ensure_min_colours, lean_dir, limb_pose, loopcuts

KIND = "flower_plant"
FAMILY = "nature"
BUDGETS = ("tiny", "small")
TAGS = ("array", "tilted", "thin", "axisym", "hierarchy")

THEMES = {
    "daisy": {"stem": "#3F7D38", "leaf": "#4E9442", "centre": "#F2B729", "petal": "#F4F1EA",
              "petal2": "#E8DFC8", "soil": "#5A4232", "accent": "#D97724"},
    "sunflower": {"stem": "#467A34", "leaf": "#568E40", "centre": "#4E2E1E", "petal": "#F5C42E",
                  "petal2": "#E89E24", "soil": "#5C4430", "accent": "#D45526"},
    "tulip_pink": {"stem": "#3A753C", "leaf": "#4B8B4A", "centre": "#F4D046", "petal": "#E8648C",
                   "petal2": "#D64C78", "soil": "#584030", "accent": "#F7E99E"},
    "lavender": {"stem": "#427344", "leaf": "#548A56", "centre": "#F0D264", "petal": "#9B6FD6",
                 "petal2": "#7E52BA", "soil": "#5A4434", "accent": "#E882B8"},
    "poppy": {"stem": "#3E7A3A", "leaf": "#4F9148", "centre": "#2E2A28", "petal": "#E04234",
              "petal2": "#C43024", "soil": "#543E2E", "accent": "#F4D03F"},
}
THEME_NAMES = ("daisy", "sunflower", "tulip_pink", "lavender", "poppy")

LEVELS = [
    {"sseg": 4, "cseg": 5, "crings": 3, "petal": ("cone", 4), "cuts": 0, "base": ("uv", 5, 3)},
    {"sseg": 5, "cseg": 6, "crings": 3, "petal": ("box",), "cuts": 0, "base": ("uv", 5, 3)},
    {"sseg": 5, "cseg": 6, "crings": 3, "petal": ("uv", 4, 3), "cuts": 0, "base": ("uv", 6, 3)},
    {"sseg": 6, "cseg": 6, "crings": 3, "petal": ("uv", 5, 3), "cuts": 1, "base": ("ico", 1)},
    {"sseg": 6, "cseg": 8, "crings": 4, "petal": ("uv", 6, 3), "cuts": 1, "base": ("ico", 1)},
    {"sseg": 8, "cseg": 8, "crings": 4, "petal": ("uv", 6, 4), "cuts": 2, "base": ("ico", 1)},
    {"sseg": 8, "cseg": 10, "crings": 5, "petal": ("uv", 8, 4), "cuts": 3, "base": ("ico", 2)},
    {"sseg": 8, "cseg": 12, "crings": 6, "petal": ("uv", 8, 5), "cuts": 4, "base": ("ico", 2)},
    {"sseg": 10, "cseg": 14, "crings": 7, "petal": ("uv", 10, 5), "cuts": 5, "base": ("ico", 2)},
    {"sseg": 12, "cseg": 16, "crings": 8, "petal": ("uv", 12, 6), "cuts": 7, "base": ("ico", 2)},
    {"sseg": 14, "cseg": 16, "crings": 10, "petal": ("uv", 14, 7), "cuts": 10, "base": ("ico", 2)},
]
START = {"tiny": 3, "small": 6}
MAX_PARTS = {"tiny": 12, "small": 24}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    max_n = 3 if budget == "tiny" else 5
    if plain:
        p["n"] = 1 if chance(rng, 0.40) else int(rng.integers(2, max_n + 1))
    else:
        p["n"] = 1 if chance(rng, 0.34 if preset == "hard" else 0.28) else int(rng.integers(2, max_n + 1))

    # keep >= 0.55 m in hard so thin stems (sd < 0.02 D) stay well above dmin(sseg, feat)
    lo_h = 0.56 if preset == "hard" else 0.30
    p["H"] = snap(draw(rng, preset, 0.72, lo_h, 1.20), 0.01)
    p["stem_d"] = float(rng.uniform(0.015, 0.022)) if preset == "hard" else draw(rng, preset, 0.024, 0.016, 0.034)
    is_axisym = (p["n"] == 1) and (plain or chance(rng, 0.88))
    max_petals = 8 if (budget == "tiny" and p["n"] >= 3) else (10 if (budget == "tiny" and p["n"] == 2) else 12)
    # 8 petals matches the 8 orbit views (45 deg) so upright single flowers are truly axisymmetric
    p["n_petals"] = 8 if (plain or is_axisym) else int(rng.integers(5, max_petals + 1))
    p["petal_tilt"] = draw(rng, preset, 26.0, 15.0, 56.0)       # degrees above horizontal
    p["petal_len"] = draw(rng, preset, 0.22, 0.16, 0.32)        # x H
    p["centre_d"] = draw(rng, preset, 0.16, 0.11, 0.24)         # x H
    p["head_tilt"] = 0.0 if is_axisym else float(rng.uniform(10.0, 30.0))
    p["phase"] = snap_angle(float(rng.uniform(0, 360)))

    p["stem_h"] = [1.0] + sorted([float(rng.uniform(0.55, 0.88)) for _ in range(4)], reverse=True)
    p["stem_lean"] = [0.0 if p["n"] == 1 else float(rng.uniform(8.0, 22.0)) for _ in range(5)]
    p["stem_az_jit"] = [float(rng.uniform(-16, 16)) for _ in range(5)]
    p["head_scale"] = [1.0] + [float(rng.uniform(0.75, 0.96)) for _ in range(4)]

    # paired leaves via mirror_op="x", or 4-leaf radial rosette on axisym single upright
    p["is_axisym"] = is_axisym
    p["leaf_mode"] = "radial" if is_axisym else "mirror"
    p["n_leaf_pairs"] = 1 if (budget == "tiny" or plain or is_axisym) else int(rng.integers(1, 3))
    p["leaf_len"] = float(rng.uniform(0.14, 0.19)) if is_axisym else draw(rng, preset, 0.24, 0.18, 0.34)
    p["leaf_tilt"] = float(rng.uniform(28.0, 42.0)) if is_axisym else draw(rng, preset, 34.0, 20.0, 52.0)
    p["buds"] = (not plain) and (not is_axisym) and (budget == "small") and p["n"] <= 3 and chance(rng, 0.45)
    p["pistil"] = (not plain) and chance(rng, 0.55 if preset == "hard" else 0.35)

    theme = "daisy" if plain else THEME_NAMES[int(rng.integers(0, len(THEME_NAMES)))]
    jit = 0.0 if plain else 0.08
    p["colours"] = {k: jitter_colour(rng, v, jit) for k, v in THEMES[theme].items()}
    return p


def _petal_width(r_in, L_p, tilt_deg, m, target_w, pspec, tp):
    """Largest petal width that stays clear of adjacent radial copies at every ring along the petal."""
    c = float(np.cos(np.radians(tilt_deg)))
    s = float(np.sin(np.radians(tilt_deg)))
    sin_m = float(np.sin(np.pi / m))
    r_inner = max(r_in - 0.5 * tp * s, 0.004)
    if pspec[0] == "box":
        return min(target_w, 1.65 * r_inner * sin_m)
    if pspec[0] == "cone":
        cap = target_w
        for u in (0.0, 0.25, 0.50):
            r_u = r_inner + u * L_p * c
            cap = min(cap, 1.65 * r_u * sin_m / max(1.0 - u, 0.2))
        return cap
    # uvsphere: widest vertices occur at rings lat_1..lat_{rings-1}; at odd rings=3, lat_1 is already full width!
    rings = pspec[2]
    u_first = 0.5 * (1.0 - float(np.cos(np.pi / rings)))
    r_u = r_inner + u_first * L_p * c
    return min(target_w, 1.65 * r_u * sin_m)


def _blueprint(p, budget, lv):
    H = p["H"]
    n = p["n"]
    diag = float(np.linalg.norm([0.65 * H, 0.65 * H, H]))
    f = feature_floor(diag)
    feat = f / 3.0
    bp = Blueprint(KIND, budget, p["colours"])
    max_p = MAX_PARTS[budget]
    used = 0

    t_blade = snap(max(0.008 * H, 2.5 * feat), 0.002)
    sd0 = snap(max(p["stem_d"] * H, dmin(lv["sseg"], feat)), 0.002)

    if n >= 2:
        base_r = snap(max(0.16 * H, 2.2 * sd0), 0.005)
        base_h = snap(max(0.08 * H, 3.0 * f), 0.005)
        bspec = lv["base"]
        bprim = ({"type": "uvsphere", "segments": bspec[1], "rings": bspec[2], "size": [2 * base_r, 1.85 * base_r, base_h]}
                 if bspec[0] == "uv"
                 else {"type": "icosphere", "subdiv": bspec[1], "size": [2 * base_r, 1.85 * base_r, base_h]})
        bp.add(PartSpec("base", "mound", None, "soil", bprim,
                        attach="ground", world=R(0, 0, p["phase"])))
        used += 1
        stem_parent = "base"
    else:
        base_r = 0.0
        base_h = 0.0
        stem_parent = None

    c0_info = None
    for i in range(n):
        need = 3 if (n >= 3 and budget == "tiny" and i > 0) else 4
        if used + need > max_p and i > 0:
            break
        hi = p["stem_h"][i] * H
        scale = p["head_scale"][i]
        cd = snap(max(p["centre_d"] * H * scale, dmin(lv["cseg"], feat) * 1.4), 0.005)
        ch = snap(max(0.42 * cd, 3.0 * f), 0.004)
        Lp = snap(max(p["petal_len"] * H * scale, 4.0 * f), 0.005)
        sd = snap(max(sd0 * (0.88 if i > 0 else 1.0), dmin(lv["sseg"], feat)), 0.004)

        if i == 0 and n == 1:
            az = p["phase"]
            base_pt = np.array([0.0, 0.0, 0.0])
            sink = 0.0
        else:
            az = p["phase"] + i * (360.0 / n) + p["stem_az_jit"][i]
            a = np.radians(az)
            r_off = 0.35 * base_r if n >= 2 else 0.0
            base_pt = np.array([r_off * np.cos(a), r_off * np.sin(a), 0.55 * base_h])
            sink = 0.30 * base_h

        d_stem = lean_dir(p["stem_lean"][i], az)
        stem_h = snap(max(hi - 0.55 * ch, 6.0 * f), 0.005)
        stem_len = snap(stem_h + sink, 0.005)
        stem_det = [("taper", {"axis": "z", "factor": 0.85})] + loopcuts(lv["cuts"], 0.15, 0.85)
        sname = f"stem_{i}"
        s_pose = limb_pose(base_pt, d_stem, sink) if (p["stem_lean"][i] > 0.01 or sink > 0) else np.eye(4)
        bp.add(PartSpec(sname, "stem", stem_parent, "stem",
                        {"type": "cyl", "segments": lv["sseg"], "size": [sd, sd, stem_len]},
                        attach="ground" if stem_parent is None else "in_base",
                        details=stem_det, world=s_pose))
        used += 1

        # flower centre disc on top of stem, tilted toward head_tilt
        top_pt = base_pt + d_stem * stem_h
        head_tilt = p["head_tilt"] if (n == 1) else max(p["head_tilt"], p["stem_lean"][i])
        d_head = lean_dir(head_tilt, az)
        c_sink = min(0.32 * ch, 0.15 * stem_h)
        c_pose = limb_pose(top_pt, d_head, c_sink, spin=snap_angle(az))
        cname = f"centre_{i}"
        bp.add(PartSpec(cname, "flower_centre", sname, "centre",
                        {"type": "uvsphere", "segments": lv["cseg"], "rings": lv["crings"],
                         "size": [cd, cd, ch]},
                        attach="on_stem_top", world=c_pose))
        used += 1
        if i == 0:
            c0_info = (cname, c_pose, cd, ch)

        # radial ring of 5-12 broad oval petals tilted 15-60 deg around centre
        m = p["n_petals"]
        r_in = 0.42 * cd
        w_target = min(0.55 * Lp, 0.85 * cd)
        pspec = lv["petal"]
        pseg = pspec[1] if pspec[0] in ("uv", "cone") else 4
        ring_lat = np.sin(np.pi / pspec[2]) if pspec[0] == "uv" else 1.0
        tp_min = 2.4 * feat / (float(np.sin(np.pi / pseg)) * float(ring_lat)) if pspec[0] == "uv" else 2.6 * feat
        tp = snap(max(t_blade, tp_min), 0.002)
        wp = snap(_petal_width(r_in, Lp, p["petal_tilt"], m, w_target, pspec, tp), 0.004)
        wp = max(wp, snap(2.2 * feat, 0.004))
        tilt_rad_from_z = 90.0 - p["petal_tilt"]
        pre_petal = T(r_in, 0.0, 0.48 * ch) @ R(0, tilt_rad_from_z, 0)
        pcol = "petal" if i % 2 == 0 else "petal2"
        if pspec[0] == "box":
            p_prim = {"type": "box", "size": [tp, wp, Lp]}
        elif pspec[0] == "cone":
            p_prim = {"type": "cone", "segments": pspec[1], "size": [tp, wp, Lp]}
        else:
            p_prim = {"type": "uvsphere", "segments": pspec[1], "rings": pspec[2], "size": [tp, wp, Lp]}
        bp.add(PartSpec(f"petals_{i}", "petal", cname, pcol,
                        p_prim,
                        attach="around_centre", pre=pre_petal,
                        arrays=[{"mode": "radial", "count": m, "axis": "z", "angle": 360}],
                        world=c_pose @ R(0, 0, snap_angle(az + 180.0 / m))))
        used += 1

        # broad paired leaves on the stem (mirror_op="x" or 4-leaf radial rosette)
        if used < max_p and (i < 3 or budget == "small"):
            Ll = snap(max(p["leaf_len"] * H * scale, 4.0 * f), 0.005)
            lspec = ("box",) if pspec[0] == "box" else (("cone", 4) if pspec[0] == "cone" else ("uv", 5, 3))
            lseg = lspec[1] if lspec[0] in ("uv", "cone") else 4
            l_lat = np.sin(np.pi / lspec[2]) if lspec[0] == "uv" else 1.0
            tl_min = 2.4 * feat / (float(np.sin(np.pi / lseg)) * float(l_lat)) if lspec[0] == "uv" else 2.6 * feat
            tl = snap(max(t_blade, tl_min), 0.002)
            # uvsphere pole has 0 thickness at z_local=0; box/cone needs offset past half-thickness projection
            # keep >= 0.002 m clear of x = 0 so mirror_ops=["x"] never welds a bottom edge
            x_clear = 0.0022 if lspec[0] == "uv" else 0.55 * tl * float(np.sin(np.radians(p["leaf_tilt"]))) + 0.0022
            r_l_in = min(max(0.30 * sd, x_clear), max(0.45 * sd, x_clear))
            l_count = 4
            if p["leaf_mode"] == "radial" and n == 1:
                wl = snap(max(_petal_width(r_l_in, Ll, p["leaf_tilt"], l_count, 0.46 * Ll, lspec, tl), 1.6 * tl),
                          0.004)
            else:
                wl = snap(max(0.46 * Ll, 3.5 * f), 0.004)
            if lspec[0] == "box":
                l_prim = {"type": "box", "size": [tl, wl, Ll]}
            elif lspec[0] == "cone":
                l_prim = {"type": "cone", "segments": lspec[1], "size": [tl, wl, Ll]}
            else:
                l_prim = {"type": "uvsphere", "segments": lspec[1], "rings": lspec[2], "size": [tl, wl, Ll]}
            for k in range(p["n_leaf_pairs"] if i == 0 else 1):
                if used >= max_p:
                    break
                frac = (0.18 if p["leaf_mode"] == "radial" and n == 1 else 0.36) + 0.22 * k
                z_l = sink + frac * stem_h
                l_pose = s_pose @ T(0, 0, z_l) @ R(0, 0, snap_angle(90.0 * k))
                if p["leaf_mode"] == "radial" and n == 1:
                    pre_l = T(r_l_in, 0.0, 0.0) @ R(0, 90.0 - p["leaf_tilt"], 0)
                    bp.add(PartSpec(f"leaves_{i}_{k}", "leaf", sname, "leaf",
                                    l_prim,
                                    attach="on_stem_ring", pre=pre_l,
                                    arrays=[{"mode": "radial", "count": l_count, "axis": "z", "angle": 360}],
                                    world=l_pose))
                else:
                    # mirror_op="x" creates an opposite leaf pair across the stem's local x=0
                    pre_l = T(r_l_in, 0.0, 0.0) @ R(0, 90.0 - p["leaf_tilt"], 0)
                    bp.add(PartSpec(f"leaves_{i}_{k}", "leaf", sname, "leaf",
                                    l_prim,
                                    attach="on_stem_pair", pre=pre_l,
                                    mirror_ops=["x"],
                                    world=l_pose))
                used += 1

        # optional small buds along upper stem via linear_array
        if p["buds"] and i == 0 and used < max_p:
            bd = snap(max(1.5 * sd, dmin(5, feat)), 0.004)
            z_b = sink + 0.68 * stem_h
            step_z = snap(max(0.08 * H, 1.4 * bd), 0.004)
            bp.add(PartSpec("buds_0", "bud", sname, "petal2",
                            {"type": "uvsphere", "segments": 5, "rings": 3, "size": [bd, bd, snap(1.3 * bd, 0.004)]},
                            attach="along_stem",
                            pre=T(0.45 * sd, 0.0, z_b) @ R(0, 35, 0),
                            arrays=[{"mode": "linear", "count": 2, "offset": [0.0, 0.0, step_z]}],
                            world=s_pose))
            used += 1

    if p["pistil"] and c0_info is not None and used < max_p:
        cname0, c_pose0, cd0, ch0 = c0_info
        used_now = list(dict.fromkeys(bp.colours[q.colour].upper() for q in bp.parts))
        p_col = "accent" if len(used_now) < 6 else "petal2"
        pd = snap(max(0.28 * cd0, dmin(5, feat)), 0.004)
        ph = snap(max(0.55 * ch0, 2.5 * f), 0.004)
        bp.add(PartSpec("pistil_0", "pistil", cname0, p_col,
                        {"type": "uvsphere", "segments": 5, "rings": 3, "size": [pd, pd, ph]},
                        attach="on_centre_top", world=c_pose0 @ T(0, 0, 0.62 * ch0)))

    ensure_min_colours(bp, ("petal", "centre", "stem", "leaf", "petal2", "soil"))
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
