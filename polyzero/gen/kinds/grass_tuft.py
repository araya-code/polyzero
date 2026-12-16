"""grass_tuft (nature): 6-24 thin tapered blades in 1-3 radial rings leaning outward 10-50 deg, varied lengths,
thin central/arching culm blades and optional seed heads; 0.22-1.50 m tall. tiny budget only.

Tree: base (turf clump, root) -> ring_0 / ring_1 / ring_2 (radial arrays of tapered cone(4) blades);
base -> culm_i (-> seed_i); ring_0 -> seeds_ring (optional).

Contact & flush: every blade and culm starts sunk inside the turf base; radial blades stay spaced within
1.65 * r_in * sin(pi / m) and rings step outward in radius and tilt so copies never self-intersect.
"""
import numpy as np

from ..grammar import (Blueprint, GenError, PartSpec, R, T, chance, draw, feature_floor, fit_budget,
                       jitter_colour, snap, snap_angle)
from ..parts_nature_b import dmin, ensure_min_colours, lean_dir, limb_pose

KIND = "grass_tuft"
FAMILY = "nature"
BUDGETS = ("tiny",)
TAGS = ("array", "tilted", "thin", "axisym")

THEMES = {
    "meadow": {"soil": "#465E2E", "grass": "#448B3B", "grass2": "#60A648", "grass3": "#32702E", "seed": "#DFC25C"},
    "lush": {"soil": "#3C572A", "grass": "#3A8234", "grass2": "#549E44", "grass3": "#2B662B", "seed": "#E8CE6B"},
    "savanna": {"soil": "#6E5E36", "grass": "#8FA03C", "grass2": "#B5B248", "grass3": "#6E7E32", "seed": "#E6CB78"},
    "reed": {"soil": "#465232", "grass": "#4F8548", "grass2": "#6DA05C", "grass3": "#3A6838", "seed": "#C99652"},
}
THEME_NAMES = ("meadow", "lush", "savanna", "reed")

LEVELS = [
    {"bseg": 5, "brings": 3, "blade": ("cone", 4), "sseg": 4, "srings": 3, "b_sub": 0},
    {"bseg": 6, "brings": 3, "blade": ("cone", 4), "sseg": 5, "srings": 3, "b_sub": 0},
    {"bseg": 6, "brings": 4, "blade": ("cone", 4), "sseg": 5, "srings": 3, "b_sub": 1},
    {"bseg": 8, "brings": 4, "blade": ("cone", 4), "sseg": 6, "srings": 3, "b_sub": 1},
    {"bseg": 8, "brings": 5, "blade": ("box",), "sseg": 6, "srings": 4, "b_sub": 1},
    {"bseg": 10, "brings": 5, "blade": ("box",), "sseg": 6, "srings": 4, "b_sub": 1},
    {"bseg": 10, "brings": 6, "blade": ("uv", 4, 3), "sseg": 8, "srings": 4, "b_sub": 1},
    {"bseg": 12, "brings": 6, "blade": ("uv", 5, 3), "sseg": 8, "srings": 4, "b_sub": 1},
]
START = {"tiny": 3}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    # keep >= 0.42 m in hard so thin individual culms/blades stay safely above 2 * weld
    lo_h = 0.44 if preset == "hard" else 0.24
    p["H"] = snap(draw(rng, preset, 0.72, lo_h, 1.50), 0.01)
    p["is_axisym"] = plain or chance(rng, 0.36 if preset == "hard" else 0.30)

    if plain:
        p["n_rings"] = 2
        p["counts"] = [6, 8, 0]
    else:
        p["n_rings"] = int(rng.integers(1, 4))
        if p["n_rings"] == 1:
            p["counts"] = [8 if p["is_axisym"] else int(rng.integers(7, 11)), 0, 0]
        elif p["n_rings"] == 2:
            c0 = 8 if p["is_axisym"] else int(rng.integers(5, 9))
            c1 = 8 if p["is_axisym"] else int(rng.integers(6, 9))
            p["counts"] = [c0, c1, 0]
        else:
            p["counts"] = [8 if p["is_axisym"] else int(rng.integers(5, 8)),
                           8 if p["is_axisym"] else int(rng.integers(6, 9)),
                           8 if p["is_axisym"] else int(rng.integers(6, 9))]

    p["tilts"] = [
        draw(rng, preset, 16.0, 10.0, 24.0),
        draw(rng, preset, 30.0, 22.0, 38.0),
        draw(rng, preset, 43.0, 34.0, 50.0),
    ]
    p["lengths"] = [
        draw(rng, preset, 0.90, 0.78, 1.00),
        draw(rng, preset, 0.72, 0.58, 0.85),
        draw(rng, preset, 0.52, 0.40, 0.66),
    ]
    p["blade_w"] = draw(rng, preset, 0.085, 0.055, 0.12)         # x H (capped per ring)
    p["phase"] = snap_angle(float(rng.uniform(0, 360)))

    # 1-2 individual thin culm blades (guarantees thin PCA extent < 0.02 D) + optional seed heads
    p["n_culms"] = 1 if p["is_axisym"] else int(rng.integers(1, 3))
    p["culm_tilt"] = [0.0 if p["is_axisym"] else float(rng.uniform(10.0, 28.0)),
                      float(rng.uniform(14.0, 34.0))]
    p["culm_az"] = [float(rng.uniform(0, 360)), float(rng.uniform(0, 360))]
    p["seeds"] = True if preset == "hard" else (not plain and chance(rng, 0.55))

    theme = "meadow" if plain else THEME_NAMES[int(rng.integers(0, len(THEME_NAMES)))]
    jit = 0.0 if plain else 0.08
    p["colours"] = {k: jitter_colour(rng, v, jit) for k, v in THEMES[theme].items()}
    return p


def _blueprint(p, budget, lv):
    H = p["H"]
    diag = float(np.linalg.norm([0.75 * H, 0.75 * H, H]))
    f = feature_floor(diag)
    feat = f / 3.0
    bp = Blueprint(KIND, budget, p["colours"])

    # mossy turf clump base wide enough to space blades cleanly as lush broad ribbons
    br_scale = 0.19 if p["n_rings"] == 1 else (0.22 if p["n_rings"] == 2 else 0.25)
    base_r = snap(max(br_scale * H, 5.5 * f), 0.005)
    base_h = snap(max(0.08 * H, 3.0 * f), 0.004)
    if lv["b_sub"] == 0:
        bprim = {"type": "uvsphere", "segments": lv["bseg"], "rings": lv["brings"],
                 "size": [2 * base_r, 2 * base_r if p["is_axisym"] else snap(1.86 * base_r, 0.005), base_h]}
    else:
        bprim = {"type": "icosphere", "subdiv": 1,
                 "size": [2 * base_r, 2 * base_r if p["is_axisym"] else snap(1.86 * base_r, 0.005), base_h]}
    bp.add(PartSpec("base", "mound", None, "soil", bprim,
                    attach="ground", world=R(0, 0, p["phase"])))

    bspec = lv["blade"]
    t_blade = snap(max(0.008 * H, 2.5 * feat), 0.002)
    colours = ("grass", "grass2", "grass3")

    for r_idx in range(p["n_rings"]):
        m = p["counts"][r_idx]
        tilt = p["tilts"][r_idx]
        Lb = snap(max(p["lengths"][r_idx] * H, 6.0 * f), 0.005)
        r_in = (0.46 + 0.14 * r_idx) * base_r
        z_in = (0.58 - 0.08 * r_idx) * base_h
        if bspec[0] == "uv":
            ring_lat = float(np.sin(np.pi / bspec[2]))
            tb_min = 2.4 * feat / (float(np.sin(np.pi / bspec[1])) * ring_lat)
            tb = snap(max(t_blade, tb_min), 0.002)
        else:
            tb = snap(max(t_blade, 2.4 * feat), 0.002)
        # keep blades in a radial ring apart even at their inner corner (r_in - 0.5 * tb * cos(tilt))
        r_inner = max(r_in - 0.5 * tb * float(np.cos(np.radians(tilt))), 0.004)
        w_cap = 1.55 * r_inner * float(np.sin(np.pi / m))
        wb = snap(max(min(p["blade_w"] * H, w_cap), 2.4 * feat), 0.004)
        if bspec[0] == "uv":
            prim = {"type": "uvsphere", "segments": bspec[1], "rings": bspec[2], "size": [tb, wb, Lb]}
        elif bspec[0] == "box":
            prim = {"type": "box", "size": [tb, wb, Lb]}
        else:
            prim = {"type": "cone", "segments": bspec[1], "size": [tb, wb, Lb]}

        phase_r = p["phase"] + (180.0 / m if r_idx % 2 else 0.0)
        pre_r = T(r_in, 0.0, z_in) @ R(0, tilt, 0)
        bp.add(PartSpec(f"blades_{r_idx}", "blade", "base", colours[r_idx % 3], prim,
                        attach="radial_ring", pre=pre_r,
                        arrays=[{"mode": "radial", "count": m, "axis": "z", "angle": 360}],
                        world=R(0, 0, snap_angle(phase_r))))

    # 1-2 individual thin culm blades (each its own PartMesh -> thin extent < 0.02 D) + optional seed heads
    for k in range(p["n_culms"]):
        ctilt = p["culm_tilt"][k]
        caz = p["culm_az"][k]
        Lc = snap(max((1.02 - 0.14 * k) * H, 6.0 * f), 0.005)
        tc = snap(max(0.007 * H, 2.5 * feat), 0.002)
        wc = snap(max(min(0.048 * H, 0.45 * base_r), 3.0 * feat), 0.004)
        base_pt = np.array([0.0, 0.0, 0.55 * base_h]) if ctilt < 0.5 else np.array([
            0.22 * base_r * np.cos(np.radians(caz)),
            0.22 * base_r * np.sin(np.radians(caz)),
            0.55 * base_h,
        ])
        d_c = lean_dir(ctilt, caz)
        c_pose = limb_pose(base_pt, d_c, 0.25 * base_h, spin=snap_angle(caz))
        cname = f"culm_{k}"
        c_prim = {"type": "cone", "segments": 4, "size": [tc, wc, Lc]} if not p["seeds"] else {
            "type": "box", "size": [tc, snap(max(tc, 2.0 * tc), 0.002), Lc]}
        bp.add(PartSpec(cname, "culm", "base", "grass2" if k == 0 else "grass", c_prim,
                        attach="in_clump", world=c_pose))

        if p["seeds"]:
            sh = snap(max(0.11 * Lc, 3.5 * f), 0.004)
            sd_h = snap(max(0.75 * wc, dmin(lv["sseg"], feat)), 0.004)
            s_pt = base_pt + d_c * (Lc - 0.25 * base_h)
            bp.add(PartSpec(f"seed_{k}", "seed_head", cname, "seed",
                            {"type": "uvsphere", "segments": lv["sseg"], "rings": lv["srings"],
                             "size": [sd_h, sd_h, sh]},
                            attach="on_culm_tip",
                            world=limb_pose(s_pt, d_c, 0.30 * sh, spin=snap_angle(caz))))

    ensure_min_colours(bp, ("grass", "grass2", "soil", "seed", "grass3"))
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
