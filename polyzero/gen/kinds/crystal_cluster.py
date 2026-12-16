"""crystal_cluster (medieval_fantasy): hexagonal prisms (6-seg cyl + cone tip) of varied length radiating
from a faceted rock base at 15-60 deg, one tall central crystal, 3-12 satellite crystals (radial rings +
asymmetric heroes), optional small crystals growing out of the larger ones; 0.3-3 m tall.

Tree: rock_main -> {rock_sub, pebbles, main_body -> {main_tip, mini_a -> mini_a_tip},
      ring_a_body -> ring_a_tip, ring_b_body -> ring_b_tip, side_body -> {side_tip, mini_b -> mini_b_tip}}.
Flush rule: hexagonal tips stack cleanly on their prism tops with opposite normals; crystals sink cleanly into
the rock base with radial copies spaced outside each other's reach so no copies self-intersect.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, fit_budget, snap
from ..parts_medieval_b import Convex, aim, cuts, distinct, lowest, palette, rz, unique_colour

KIND = "crystal_cluster"
FAMILY = "medieval_fantasy"
BUDGETS = ("tiny", "small")
TAGS = ("array", "tilted", "hierarchy")

BASE = {
    "rock": "#5C6068",
    "rock2": "#484B52",
    "crystal": "#7C4DFF",
    "crystal2": "#9E7BFF",
    "accent": "#E0B43C",
}
ROCKS = ("#5C6068", "#6B645C", "#4A4E56", "#78726A", "#3E434C")
CRYSTAL_THEMES = (
    ("#7A42C4", "#A472EC", "#D9A93B"),  # amethyst + gold
    ("#2C72C4", "#5CA4EC", "#E8D258"),  # sapphire + citrine
    ("#2C9460", "#58C88E", "#A472EC"),  # emerald + amethyst
    ("#B8324C", "#E4627A", "#E8C84E"),  # ruby + gold
    ("#2C9AA4", "#6AD4DC", "#E07B3C"),  # aqua + amber
    ("#C88A24", "#F0BE52", "#4E9AE0"),  # citrine + sapphire
)

# rock_sub: icosphere subdiv for rock_main; sub2: subdiv for secondary rock/pebbles; cuts: loopcuts on main crystal
LEVELS = [
    {"rock_sub": 1, "sub2": 1, "cuts": 0, "pebbles": False, "bevel": False},
    {"rock_sub": 1, "sub2": 1, "cuts": 1, "pebbles": False, "bevel": False},
    {"rock_sub": 2, "sub2": 1, "cuts": 2, "pebbles": False, "bevel": True},
    {"rock_sub": 2, "sub2": 1, "cuts": 3, "pebbles": True, "bevel": True},
    {"rock_sub": 2, "sub2": 2, "cuts": 4, "pebbles": True, "bevel": True},
]
START = {"tiny": 1, "small": 3}


def _params(rng, budget, preset):
    p = {}
    p["H"] = snap(draw(rng, preset, 1.20, 0.35, 3.00), 0.05)
    p["rock_w"] = draw(rng, preset, 0.64, 0.50, 0.85)
    p["rock_h"] = draw(rng, preset, 0.24, 0.18, 0.32)
    p["rock_sub"] = (budget == "small") and (preset != "plain") and chance(rng, 0.70)
    p["main_tilt"] = draw(rng, preset, 6.0, 0.0, 14.0) if preset != "plain" else 0.0
    p["main_az"] = float(rng.uniform(0.0, 360.0))
    p["main_d"] = draw(rng, preset, 0.15, 0.11, 0.20)
    p["main_h"] = draw(rng, preset, 0.72, 0.62, 0.85)

    p["n_a"] = draw_int(rng, preset, 4, 3, 5)
    p["tilt_a"] = draw(rng, preset, 34.0, 18.0, 54.0)
    p["len_a"] = draw(rng, preset, 0.44, 0.32, 0.56)
    p["d_a"] = draw(rng, preset, 0.095, 0.072, 0.125)

    p["has_b"] = True if preset == "plain" else chance(rng, 0.70)
    p["n_b"] = draw_int(rng, preset, 3, 3, 4)
    p["tilt_b"] = min(64.0, max(draw(rng, preset, 48.0, 32.0, 62.0), p["tilt_a"] + 12.0))
    p["len_b"] = draw(rng, preset, 0.34, 0.26, 0.44)
    p["d_b"] = draw(rng, preset, 0.072, 0.055, 0.095)

    p["has_side"] = True if preset == "plain" else chance(rng, 0.75)
    p["side_tilt"] = draw(rng, preset, 26.0, 15.0, 45.0)
    p["side_az"] = float(rng.uniform(0.0, 360.0))
    p["side_len"] = draw(rng, preset, 0.54, 0.42, 0.68)
    p["side_d"] = draw(rng, preset, 0.11, 0.085, 0.14)

    p["mini_a"] = True if preset == "plain" else chance(rng, 0.70)
    p["mini_b"] = (budget == "small") and p["has_side"] and chance(rng, 0.65)
    p["n_peb"] = int(rng.integers(3, 5))
    p["rock_rot"] = (0.0, 0.0, float(rng.uniform(0, 360)))

    c = palette(rng, BASE, preset, 0.08)
    if preset != "plain":
        c["rock"] = palette(rng, {"r": str(rng.choice(ROCKS))}, preset, 0.06)["r"]
        c["rock2"] = palette(rng, {"r": str(rng.choice(ROCKS))}, preset, 0.06)["r"]
        c1, c2, acc = CRYSTAL_THEMES[int(rng.integers(0, len(CRYSTAL_THEMES)))]
        th = palette(rng, {"c1": c1, "c2": c2, "acc": acc}, preset, 0.06)
        c["crystal"], c["crystal2"], c["accent"] = th["c1"], th["c2"], th["acc"]
    else:
        c["rock2"] = c["rock"]
    if c["crystal"] == c["rock"]:
        c["crystal"] = BASE["crystal"]
    if c["accent"] in (c["rock"], c["crystal"]):
        unique_colour(c, "accent", ["rock", "rock2", "crystal", "crystal2"], BASE["accent"])
    p["colours"] = c
    return p


def _crystal_pair(bp, name, parent, colour, d, L, h_tip, pose, lv_cuts, f, world_only=False, pre=None, arrays=None,
                  attach="on_rock"):
    """Add a hexagonal prism (cyl 6) + stacked hexagonal pyramid tip (cone 6)."""
    cdet = cuts("z", lv_cuts, 0.2, 0.8) if (world_only and lv_cuts > 0 and L >= 4.0 * f) else []
    if world_only:
        bp.add(PartSpec(f"{name}_body", "crystal", parent, colour,
                        {"type": "cyl", "segments": 6, "size": [d, d, round(L, 4)]},
                        attach=attach, details=cdet, world=pose))
        bp.add(PartSpec(f"{name}_tip", "tip", f"{name}_body", colour,
                        {"type": "cone", "segments": 6, "size": [d, d, round(h_tip, 4)]},
                        attach="on_prism_top", world=pose @ T(0.0, 0.0, L)))
    else:
        bp.add(PartSpec(f"{name}_body", "crystal", parent, colour,
                        {"type": "cyl", "segments": 6, "size": [d, d, round(L, 4)]},
                        attach=attach, pre=pre, arrays=arrays, world=pose))
        bp.add(PartSpec(f"{name}_tip", "tip", f"{name}_body", colour,
                        {"type": "cone", "segments": 6, "size": [d, d, round(h_tip, 4)]},
                        attach="on_prism_top", pre=pre @ T(0.0, 0.0, L), arrays=arrays, world=pose))


def _blueprint(p, budget, lv):
    H = p["H"]
    Dr = snap(p["rock_w"] * H, 0.01)
    Hr = snap(max(p["rock_h"] * H, 0.08), 0.005)
    diag = float(np.linalg.norm([Dr * 1.2, Dr * 1.2, H]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])

    # Rock base ----------------------------------------------------------------------------------------------------
    r_prim = {"type": "icosphere", "subdiv": lv["rock_sub"], "size": [Dr, round(0.88 * Dr, 4), Hr]}
    r_rot = R(*p["rock_rot"])
    r_pose = T(0.0, 0.0, -lowest(r_prim, r_rot)) @ r_rot
    bp.add(PartSpec("rock_main", "base", None, "rock", r_prim, attach="ground", world=r_pose))
    rock_cvx = Convex(r_prim, r_pose)

    if p["rock_sub"]:
        Dr2 = snap(0.58 * Dr, 0.01)
        Hr2 = snap(0.75 * Hr, 0.005)
        r2_prim = {"type": "icosphere", "subdiv": lv["sub2"], "size": [Dr2, round(0.85 * Dr2, 4), Hr2]}
        r2_rot = R(p["rock_rot"][0] * 1.2, -p["rock_rot"][1], p["rock_rot"][2] + 55.0)
        off_x = 0.28 * Dr
        off_y = 0.16 * Dr
        r2_pose = T(off_x, off_y, -lowest(r2_prim, r2_rot)) @ r2_rot
        bp.add(PartSpec("rock_sub", "base", "rock_main", "rock2", r2_prim, attach="against_rock", world=r2_pose))

    if lv["pebbles"] and budget == "small":
        dp = snap(max(0.24 * Dr, 3.5 * f), 0.005)
        hp = snap(max(0.75 * dp, 0.55 * Hr, 3.0 * f), 0.005)
        peb_prim = {"type": "icosphere", "subdiv": 1, "size": [dp, round(0.84 * dp, 4), hp]}
        r_peb = min(0.45 * Dr, max(0.39 * Dr, 0.55 * dp / float(np.sin(np.pi / p["n_peb"])) + 0.005))
        peb_pre = T(r_peb, 0.0, -lowest(peb_prim, np.eye(4)))
        bp.add(PartSpec("pebbles", "rock", "rock_main", "rock2", peb_prim, attach="around_rock",
                        pre=peb_pre, arrays=[{"mode": "radial", "count": p["n_peb"], "axis": "z", "angle": 360}],
                        world=rz(22.5)))

    # Central tall crystal -----------------------------------------------------------------------------------------
    dm = snap(max(p["main_d"] * H, 3.5 * f), 0.005)
    hm_tip = snap(max(1.35 * dm, 3.5 * f), 0.005)
    z_top_c = rock_cvx.top_at(0.0, 0.0)
    z_sink_m = (z_top_c if z_top_c is not None else 0.7 * Hr) - max(0.22 * Hr, 0.45 * dm)
    z_sink_m = max(0.05 * Hr, z_sink_m)
    Lm = snap(max(p["main_h"] * H - hm_tip, 0.30 * H), 0.01)
    mt = p["main_tilt"]
    m_dir = np.array([np.sin(np.radians(mt)) * np.cos(np.radians(p["main_az"])),
                      np.sin(np.radians(mt)) * np.sin(np.radians(p["main_az"])),
                      np.cos(np.radians(mt))])
    m_pose = T(0.0, 0.0, round(z_sink_m, 4)) @ aim(m_dir)
    _crystal_pair(bp, "main", "rock_main", "crystal", dm, Lm, hm_tip, m_pose, lv["cuts"], f, world_only=True)

    # Ring A satellite crystals (radial array) ---------------------------------------------------------------------
    na = p["n_a"]
    da = snap(max(p["d_a"] * H, 2.8 * f), 0.004)
    ha_tip = snap(max(1.25 * da, 3.0 * f), 0.004)
    ra_min = 0.65 * da / float(np.sin(np.pi / na)) + 0.008
    ra = min(max(ra_min, 0.16 * Dr), 0.34 * Dr)
    # Check minimum rock top around the ring so all copies anchor cleanly inside rock_main
    tops_a = [rock_cvx.top_at(ra * np.cos(a), ra * np.sin(a)) for a in np.radians(np.arange(na) * 360.0 / na)]
    tops_a = [t for t in tops_a if t is not None]
    za_top = min(tops_a) if tops_a else 0.55 * Hr
    za_sink = max(0.06 * Hr, za_top - max(0.14 * Hr, 0.30 * da))
    La = snap(max(p["len_a"] * H, 0.34 * H, 1.3 * Hr), 0.01)
    pre_a = T(round(ra, 4), 0.0, round(za_sink, 4)) @ R(0.0, p["tilt_a"], 0.0)
    arr_a = [{"mode": "radial", "count": na, "axis": "z", "angle": 360}]
    _crystal_pair(bp, "ring_a", "rock_main", "crystal2", da, La, ha_tip, rz(15.0), 0, f,
                  world_only=False, pre=pre_a, arrays=arr_a)

    # Ring B lower/more-tilted satellite crystals (radial array) ---------------------------------------------------
    max_parts = 12 if budget == "tiny" else 24
    if p["has_b"] and len(bp.parts) + 2 <= max_parts:
        nb = p["n_b"]
        db = snap(max(p["d_b"] * H, 2.5 * f), 0.004)
        hb_tip = snap(max(1.25 * db, 2.8 * f), 0.004)
        rb_min = 0.65 * db / float(np.sin(np.pi / nb)) + 0.008
        rb = min(max(rb_min, 0.24 * Dr), 0.38 * Dr)
        off_b = 180.0 / nb + 15.0
        tops_b = [rock_cvx.top_at(rb * np.cos(a), rb * np.sin(a))
                  for a in np.radians(off_b + np.arange(nb) * 360.0 / nb)]
        tops_b = [t for t in tops_b if t is not None]
        zb_top = min(tops_b) if tops_b else 0.45 * Hr
        zb_sink = max(0.05 * Hr, zb_top - max(0.13 * Hr, 0.30 * db))
        Lb = snap(max(p["len_b"] * H, 0.24 * H, 1.1 * Hr), 0.01)
        pre_b = T(round(rb, 4), 0.0, round(zb_sink, 4)) @ R(0.0, p["tilt_b"], 0.0) @ R(0.0, 0.0, 25.0)
        arr_b = [{"mode": "radial", "count": nb, "axis": "z", "angle": 360}]
        _crystal_pair(bp, "ring_b", "rock_main", "crystal", db, Lb, hb_tip, rz(off_b), 0, f,
                      world_only=False, pre=pre_b, arrays=arr_b)

    # Asymmetric hero tilted crystal -------------------------------------------------------------------------------
    if p["has_side"] and len(bp.parts) + 2 <= max_parts:
        ds = snap(max(p["side_d"] * H, 2.8 * f), 0.004)
        hs_tip = snap(max(1.30 * ds, 3.0 * f), 0.004)
        rs = 0.18 * Dr
        xs, ys = rs * float(np.cos(np.radians(p["side_az"]))), rs * float(np.sin(np.radians(p["side_az"])))
        zs_top = rock_cvx.top_at(xs, ys)
        zs_sink = max(0.05 * Hr, (zs_top if zs_top is not None else 0.6 * Hr) - max(0.20 * Hr, 0.45 * ds))
        Ls = snap(max(p["side_len"] * H, 0.24 * H), 0.01)
        st = p["side_tilt"]
        s_dir = np.array([np.sin(np.radians(st)) * np.cos(np.radians(p["side_az"])),
                          np.sin(np.radians(st)) * np.sin(np.radians(p["side_az"])),
                          np.cos(np.radians(st))])
        s_pose = T(round(xs, 4), round(ys, 4), round(zs_sink, 4)) @ aim(s_dir)
        _crystal_pair(bp, "side", "rock_main", "crystal2", ds, Ls, hs_tip, s_pose, min(lv["cuts"], 2), f,
                      world_only=True)

        if p["mini_b"] and len(bp.parts) + 2 <= max_parts:
            dmb = snap(max(0.45 * ds, 2.2 * f), 0.003)
            hmb_tip = snap(max(1.25 * dmb, 2.5 * f), 0.003)
            Lmb = snap(max(0.38 * Ls, 1.35 * ds, 0.12 * H), 0.005)
            mb_pose = s_pose @ T(0.0, 0.0, 0.44 * Ls) @ R(0.0, 42.0, 45.0)
            _crystal_pair(bp, "mini_b", "side_body", "accent", dmb, Lmb, hmb_tip, mb_pose, 0, f,
                          world_only=True, attach="bud_on_crystal")

    # Small crystal bud growing on main crystal (small-colour accent + hierarchy) ----------------------------------
    if p["mini_a"] and len(bp.parts) + 2 <= max_parts:
        dma = snap(max(0.42 * dm, 2.2 * f), 0.003)
        hma_tip = snap(max(1.25 * dma, 2.5 * f), 0.003)
        Lma = snap(max(0.32 * Lm, 1.35 * dm, 0.14 * H), 0.005)
        ma_pose = m_pose @ T(0.0, 0.0, 0.42 * Lm) @ R(0.0, 40.0, -75.0)
        _crystal_pair(bp, "mini_a", "main_body", "accent", dma, Lma, hma_tip, ma_pose, 0, f,
                      world_only=True, attach="bud_on_crystal")

    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
