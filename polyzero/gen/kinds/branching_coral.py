"""branching_coral (nature, held-out): thick base splitting into 3-8 tapered branches that fork again at
20-60 deg, bevel-rounded tips, clear gaps between branches (and occasional anastomosing cross-bridges in
varied/hard forming natural reef arches/loops); 0.30-2.0 m tall.

Tree: [rock_foot ->] base (root) -> branch_i -> sub_i_j [-> tip_i_j]; branch_a -> bridge_k (connects to branch_b).

Contact & flush: every branch starts inside base (diameter under base apothem); sub-branches start on parent
axis inside parent; bridges span axis-to-axis between two adjacent branches with diameter under both.
"""
import numpy as np

from ..grammar import (Blueprint, GenError, PartSpec, R, T, chance, draw, feature_floor, fit_budget,
                       jitter_colour, snap, snap_angle)
from ..parts_nature_b import bend_about, dmin, ensure_min_colours, lean_dir, limb_pose, loopcuts, perp_frame, unit

KIND = "branching_coral"
FAMILY = "nature"
BUDGETS = ("tiny", "small")
TAGS = ("tilted", "thin", "open_frame", "hierarchy")

THEMES = {
    "staghorn": {"base": "#D45D4E", "branch": "#E87868", "sub": "#F29886", "tip": "#FFD0C2", "rock": "#727670"},
    "fire": {"base": "#CC6228", "branch": "#E67D35", "sub": "#F29D4B", "tip": "#FAD278", "rock": "#6C706B"},
    "violet": {"base": "#734296", "branch": "#8E58B2", "sub": "#AC78CC", "tip": "#E0B4F5", "rock": "#70747C"},
    "teal": {"base": "#267A74", "branch": "#329990", "sub": "#4EB8AE", "tip": "#9EECE2", "rock": "#6A7270"},
    "golden": {"base": "#B87E24", "branch": "#D99B34", "sub": "#EBB64E", "tip": "#FAE088", "rock": "#6E706A"},
}
THEME_NAMES = ("staghorn", "fire", "violet", "teal", "golden")

LEVELS = [
    {"bseg": 5, "lseg": 5, "bcuts": 0, "lcuts": 0, "b_bev": 0, "l_bev": 1, "rock": ("uv", 5, 3)},
    {"bseg": 6, "lseg": 5, "bcuts": 0, "lcuts": 0, "b_bev": 1, "l_bev": 1, "rock": ("uv", 5, 3)},
    {"bseg": 6, "lseg": 6, "bcuts": 1, "lcuts": 0, "b_bev": 1, "l_bev": 2, "rock": ("uv", 6, 3)},
    {"bseg": 8, "lseg": 6, "bcuts": 1, "lcuts": 1, "b_bev": 1, "l_bev": 2, "rock": ("ico", 1)},
    {"bseg": 8, "lseg": 7, "bcuts": 2, "lcuts": 1, "b_bev": 2, "l_bev": 2, "rock": ("ico", 1)},
    {"bseg": 10, "lseg": 8, "bcuts": 2, "lcuts": 1, "b_bev": 2, "l_bev": 2, "rock": ("ico", 1)},
    {"bseg": 12, "lseg": 8, "bcuts": 3, "lcuts": 2, "b_bev": 2, "l_bev": 2, "rock": ("ico", 2)},
    {"bseg": 12, "lseg": 10, "bcuts": 4, "lcuts": 2, "b_bev": 2, "l_bev": 2, "rock": ("ico", 2)},
    {"bseg": 14, "lseg": 12, "bcuts": 5, "lcuts": 3, "b_bev": 2, "l_bev": 2, "rock": ("ico", 2)},
    {"bseg": 16, "lseg": 12, "bcuts": 6, "lcuts": 4, "b_bev": 2, "l_bev": 2, "rock": ("ico", 2)},
]
START = {"tiny": 1, "small": 5}
MAX_PARTS = {"tiny": 12, "small": 24}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    lo_h = 0.55 if preset == "hard" else 0.32
    p["H"] = snap(draw(rng, preset, 0.95, lo_h, 2.00), 0.01)
    p["base_h"] = draw(rng, preset, 0.20, 0.14, 0.26)            # x H
    p["base_d"] = draw(rng, preset, 0.22, 0.16, 0.32)            # thick coral base x H
    p["base_taper"] = round(draw(rng, preset, 0.76, 0.62, 0.88), 3)

    if budget == "tiny":
        p["n_br"] = 3 if plain else int(rng.integers(3, 5))
    else:
        p["n_br"] = 4 if plain else int(rng.integers(4, 9))

    p["phase"] = snap_angle(float(rng.uniform(0, 360)))
    p["br_lean"] = [float(rng.uniform(24, 40)) if plain else float(rng.uniform(20, 52)) for _ in range(8)]
    p["br_az_jit"] = [float(rng.uniform(-10, 10)) if plain else float(rng.uniform(-16, 16)) for _ in range(8)]
    p["br_len"] = [float(rng.uniform(0.42, 0.56)) if plain else float(rng.uniform(0.36, 0.60)) for _ in range(8)]
    p["br_dia"] = [float(rng.uniform(0.50, 0.66)) for _ in range(8)]

    p["n_sub"] = [1 if (plain or budget == "tiny") else int(rng.integers(1, 3)) for _ in range(8)]
    p["sub_u"] = [[float(rng.uniform(0.45, 0.72)) for _ in range(2)] for _ in range(8)]
    p["sub_ang"] = [[float(rng.uniform(24, 46)) if plain else float(rng.uniform(20, 56)) for _ in range(2)]
                    for _ in range(8)]
    p["sub_roll"] = [[float(rng.uniform(-65, 65)) for _ in range(2)] for _ in range(8)]
    p["sub_len"] = [[float(rng.uniform(0.42, 0.65)) for _ in range(2)] for _ in range(8)]
    p["sub_dia"] = [[float(rng.uniform(0.55, 0.74)) for _ in range(2)] for _ in range(8)]
    p["slim_subs"] = (not plain) and chance(rng, 0.55)

    # anastomosing cross-bridges between adjacent branches -> natural reef arches & open_frame holes
    if plain:
        p["bridges"] = 1 if chance(rng, 0.15) else 0
    elif preset == "hard":
        p["bridges"] = (int(rng.integers(1, 3)) if budget == "small" else 1) if chance(rng, 0.45) else 0
    else:
        p["bridges"] = 1 if chance(rng, 0.30) else 0
    p["bridge_u"] = [float(rng.uniform(0.45, 0.72)) for _ in range(2)]
    p["bridge_v"] = [float(rng.uniform(0.45, 0.72)) for _ in range(2)]

    p["rock"] = (not plain) and chance(rng, 0.50 if preset == "hard" else 0.35)
    p["n_tips"] = (2 if budget == "tiny" else int(rng.integers(3, 6))) if (
        not plain and chance(rng, 0.65 if preset == "hard" else 0.45)) else 0

    theme = "staghorn" if plain else THEME_NAMES[int(rng.integers(0, len(THEME_NAMES)))]
    jit = 0.0 if plain else 0.08
    p["colours"] = {k: jitter_colour(rng, v, jit) for k, v in THEMES[theme].items()}
    return p


def _limb_det(dia, length, factor, seg, cuts, bev_seg, f):
    d = [("taper", {"axis": "z", "factor": round(factor, 4)})]
    d += loopcuts(cuts, 0.18, 0.78)
    r_top = 0.5 * dia * factor
    bw = round(min(0.32 * r_top, 0.16 * length), 4)
    if bev_seg > 0 and bw >= max(0.005, 1.8 * f / 3.0):
        # ensure bevel ring edges stay above sliver floor
        if 2 * np.pi * (r_top - bw) / seg >= f / 2.2:
            d.append(("bevel", {"edges": "top_ring", "width": bw, "segments": bev_seg}))
    return d


def _blueprint(p, budget, lv):
    H = p["H"]
    diag = float(np.linalg.norm([0.9 * H, 0.9 * H, H]))
    f = feature_floor(diag)
    feat = f / 3.0
    bp = Blueprint(KIND, budget, p["colours"])
    max_p = MAX_PARTS[budget]
    used = 0

    bh = snap(max(p["base_h"] * H, 5.0 * f), 0.01)
    bd = snap(max(p["base_d"] * H, dmin(lv["bseg"], feat) * 1.8), 0.005)
    btf = max(p["base_taper"], round(dmin(lv["bseg"], feat) * 1.3 / bd, 3))
    b_top_d = bd * btf

    if p["rock"] and used + 1 + p["n_br"] + 2 <= max_p:
        rr = snap(max(0.82 * bd, 4.5 * f), 0.005)
        rh = snap(max(0.36 * bh, 3.0 * f), 0.004)
        rspec = lv["rock"]
        rprim = ({"type": "uvsphere", "segments": rspec[1], "rings": rspec[2], "size": [2 * rr, snap(1.75 * rr, 0.005), rh]}
                 if rspec[0] == "uv"
                 else {"type": "icosphere", "subdiv": rspec[1], "size": [2 * rr, snap(1.75 * rr, 0.005), rh]})
        bp.add(PartSpec("reef_rock", "rock", None, "rock", rprim,
                        attach="ground", world=R(0, 0, p["phase"])))
        used += 1
        base_parent = "reef_rock"
        z_base = 0.56 * rh
    else:
        base_parent = None
        z_base = 0.0

    b_det = [("taper", {"axis": "z", "factor": btf})] + loopcuts(lv["bcuts"], 0.15, 0.85)
    if lv["b_bev"] > 0:
        bw_b = round(min(0.18 * (0.5 * b_top_d), 0.15 * bh), 4)
        if bw_b >= 0.005 and 2 * np.pi * (0.5 * b_top_d - bw_b) / lv["bseg"] >= f / 2.2:
            b_det.append(("bevel", {"edges": "top_ring", "width": bw_b, "segments": lv["b_bev"]}))
    bp.add(PartSpec("base", "base", base_parent, "base",
                    {"type": "cyl", "segments": lv["bseg"], "size": [bd, bd, bh]},
                    attach="ground" if base_parent is None else "on_rock",
                    details=b_det, world=T(0, 0, z_base)))
    used += 1

    # 3-8 main branches splitting from upper base
    n_br = p["n_br"]
    lseg = lv["lseg"]
    d_lim = dmin(lseg, feat, mult=2.6)
    branches = []  # (name, base_pt, dir, L, dia, tf)
    for i in range(n_br):
        if used >= max_p:
            break
        az = p["phase"] + i * (360.0 / n_br) + p["br_az_jit"][i]
        d = lean_dir(p["br_lean"][i], az)
        z_start = z_base + (0.76 + 0.06 * (i % 2)) * bh
        r_here = 0.5 * bd * (1.0 + (btf - 1.0) * ((z_start - z_base) / bh))
        dia_max = 1.25 * r_here * float(np.cos(np.pi / lv["bseg"]))
        dia = snap(max(min(p["br_dia"][i] * b_top_d, dia_max), d_lim * 1.25), 0.004)
        L = snap(max(p["br_len"][i] * H, 2.5 * dia, 5.0 * f), 0.005)
        tf = max(0.58, round(d_lim * 1.05 / dia, 3))
        tf = min(tf, 0.92)
        base_pt = np.array([0.0, 0.0, z_start])
        name = f"branch_{i}"
        bp.add(PartSpec(name, "branch", "base", "branch",
                        {"type": "cyl", "segments": lseg, "size": [dia, dia, L]},
                        attach="from_base",
                        details=_limb_det(dia, L, tf, lseg, lv["lcuts"], lv["l_bev"], f),
                        world=limb_pose(base_pt, d, 0.0)))
        branches.append((name, base_pt, d, L, dia, tf))
        used += 1

    # cross-bridges between adjacent branches (creates natural reef loops / open_frame holes)
    if p["bridges"] > 0 and len(branches) >= 2:
        for b_k in range(min(p["bridges"], len(branches) // 2)):
            if used >= max_p:
                break
            ia = (2 * b_k) % len(branches)
            ib = (ia + 1) % len(branches)
            na, ba, da, La, dia_a, tfa = branches[ia]
            nb, bb, db, Lb, dia_b, tfb = branches[ib]
            ua, ub = p["bridge_u"][b_k % 2], p["bridge_v"][b_k % 2]
            P = ba + da * (ua * La)
            Q = bb + db * (ub * Lb)
            dist = float(np.linalg.norm(Q - P))
            da_p = dia_a * (1.0 + (tfa - 1.0) * ua)
            db_q = dia_b * (1.0 + (tfb - 1.0) * ub)
            bdia = snap(max(min(0.68 * min(da_p, db_q), 0.25 * dist), d_lim * 1.05), 0.004)
            if dist < 2.2 * bdia or bdia >= 0.92 * min(da_p, db_q):
                continue
            bp.add(PartSpec(f"bridge_{b_k}", "bridge", na, "branch",
                            {"type": "cyl", "segments": lseg, "size": [bdia, bdia, snap(dist, 0.005)]},
                            attach="cross_bridge",
                            details=loopcuts(lv["lcuts"], 0.25, 0.75),
                            world=limb_pose(P, Q - P, 0.0)))
            used += 1

    # sub-branches forking at 20-60 deg (thin in tiny/small + hierarchy depth 2)
    subs = []  # (name, P, sd, sl, sdia, stf)
    for i, (bname, base_pt, d, L, dia, tf) in enumerate(branches):
        for j in range(p["n_sub"][i]):
            if used >= max_p:
                break
            u = p["sub_u"][i][j]
            P = base_pt + d * (u * L)
            d_here = dia * (1.0 + (tf - 1.0) * u)
            e1, e2 = perp_frame(d)
            roll = np.radians(p["sub_roll"][i][j])
            toward = np.cos(roll) * e1 + np.sin(roll) * e2
            sd = bend_about(d, p["sub_ang"][i][j], toward)
            if sd[2] < -0.15:
                sd = bend_about(d, p["sub_ang"][i][j], e1)
            sdia_raw = min(p["sub_dia"][i][j] * d_here, 0.92 * d_here * float(np.cos(np.pi / lseg)))
            if p["slim_subs"] and j == 0:
                sdia_raw = min(sdia_raw, 0.017 * H)
            sdia = snap(max(sdia_raw, d_lim * 1.05), 0.003)
            if sdia >= 0.95 * d_here:
                sdia = snap(max(0.82 * d_here, d_lim), 0.003)
            sl = snap(max(p["sub_len"][i][j] * L, 2.4 * sdia, 4.5 * f), 0.005)
            stf = max(0.55, round(d_lim * 1.02 / sdia, 3))
            stf = min(stf, 0.92)
            sname = f"sub_{i}_{j}"
            bp.add(PartSpec(sname, "sub_branch", bname, "sub",
                            {"type": "cyl", "segments": lseg, "size": [sdia, sdia, sl]},
                            attach="fork_from_branch",
                            details=_limb_det(sdia, sl, stf, lseg, lv["lcuts"], lv["l_bev"], f),
                            world=limb_pose(P, sd, 0.0)))
            subs.append((sname, P, sd, sl, sdia, stf))
            used += 1

    # optional bright coral tip polyps on selected sub/branch tips (small_colour + depth 3)
    tip_hosts = subs if subs else branches
    for k in range(min(p["n_tips"], len(tip_hosts))):
        if used >= max_p:
            break
        hname, hbase, hd, hL, hdia, htf = tip_hosts[(k * 2) % len(tip_hosts)]
        td = snap(max(1.35 * hdia * htf, dmin(5, feat)), 0.004)
        tip_pt = hbase + hd * (hL - 0.12 * td)
        bp.add(PartSpec(f"tip_{k}", "polyp_tip", hname, "tip",
                        {"type": "uvsphere", "segments": 5, "rings": 3, "size": [td, td, snap(1.15 * td, 0.004)]},
                        attach="on_branch_tip",
                        world=limb_pose(tip_pt, hd, 0.45 * td)))
        used += 1

    ensure_min_colours(bp, ("branch", "base", "sub", "tip", "rock"))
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
