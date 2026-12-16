"""palm_tree (nature): a segmented trunk of 4-10 stacked, slightly flared cylinders curving by small tilts, a
plump crown hub, 7-11 fronds in two interleaved radial rows at different heights (short petiole stalk <= 12 %
of frond length, two-segment leaf blade widest near one third and drooping towards the tip), optional visible
coconuts under the crown and optional dry fronds; 3-12 m tall.

Tree: seg_0 -> seg_1 -> ... -> seg_k -> crown -> stalks_a -> blades_a1 -> blades_a2,
crown -> stalks_b -> blades_b1 -> blades_b2, crown -> coconuts, crown -> dry_frond_j.

Contact and flush: each segment stands sunk inside the flared top of the one below; the trunk top is buried in
the crown; stalks start inside the crown, inner blades start inside their stalk at an angle, outer blades start
inside the outer end of their inner blade drooping 20-62 deg (never coplanar). Ring copies are spaced so
neighbours never cross (the Judge's same-part intersection rule): half-widths stay well under r * tan(pi / m).
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, feature_floor, fit_budget, jitter_colour, snap
from ...kernel.prims import make
from ..parts_nature_a import IN_RADIUS, unit

KIND = "palm_tree"
FAMILY = "nature"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "thin", "hierarchy")

BASE = {"trunk": "#8C6D4C", "trunk2": "#7A5C3F", "crown": "#6B5A33", "frond": "#3E8E41", "frond2": "#2E7334",
        "coconut": "#4E2E16", "dry": "#B39554"}

LEVELS = [
    {"seg": 5, "cuts": 0, "hub": 1, "s_cuts": 0, "b1_cuts": 0, "b2_cuts": 0, "nut": 1},
    {"seg": 6, "cuts": 0, "hub": 1, "s_cuts": 0, "b1_cuts": 1, "b2_cuts": 0, "nut": 1},
    {"seg": 6, "cuts": 0, "hub": 2, "s_cuts": 0, "b1_cuts": 1, "b2_cuts": 1, "nut": 1},
    {"seg": 8, "cuts": 1, "hub": 2, "s_cuts": 0, "b1_cuts": 2, "b2_cuts": 1, "nut": 1},
    {"seg": 10, "cuts": 1, "hub": 2, "s_cuts": 1, "b1_cuts": 2, "b2_cuts": 2, "nut": 1},
    {"seg": 10, "cuts": 2, "hub": 2, "s_cuts": 1, "b1_cuts": 3, "b2_cuts": 2, "nut": 2},
    {"seg": 12, "cuts": 2, "hub": 2, "s_cuts": 1, "b1_cuts": 3, "b2_cuts": 2, "nut": 2},
    {"seg": 12, "cuts": 3, "hub": 2, "s_cuts": 1, "b1_cuts": 4, "b2_cuts": 3, "nut": 2},
    {"seg": 14, "cuts": 3, "hub": 2, "s_cuts": 2, "b1_cuts": 4, "b2_cuts": 3, "nut": 2},
    {"seg": 16, "cuts": 4, "hub": 2, "s_cuts": 2, "b1_cuts": 5, "b2_cuts": 4, "nut": 2},
    {"seg": 16, "cuts": 6, "hub": 2, "s_cuts": 3, "b1_cuts": 6, "b2_cuts": 4, "nut": 2},
]
START = {"small": 2, "medium": 6}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    p["H"] = snap(draw(rng, preset, 7.0, 3.0, 12.0))
    p["n_seg"] = int(rng.integers(5, 8)) if plain else int(rng.integers(4, 11))
    p["d0"] = draw(rng, preset, 0.058, 0.048, 0.075)                 # x H
    p["top"] = draw(rng, preset, 0.68, 0.56, 0.82)                    # top / base diameter
    p["flare"] = round(draw(rng, preset, 1.15, 1.08, 1.24), 3)
    if preset == "hard":
        p["bend"] = float(rng.uniform(14, 34))
    elif preset == "varied":
        p["bend"] = float(rng.uniform(0, 34))
    else:
        p["bend"] = float(rng.uniform(8, 15))
    p["bend_az"] = float(rng.uniform(0, 360))
    p["wobble"] = [float(rng.uniform(0.7, 1.3)) for _ in range(10)]
    p["hub"] = draw(rng, preset, 1.05, 0.90, 1.24)                    # crown radius / top diameter
    p["n_f"] = int(rng.integers(8, 11)) if plain else int(rng.integers(7, 12))
    p["frond"] = draw(rng, preset, 0.50, 0.40, 0.60)                  # frond length / H
    p["upper_scale"] = draw(rng, preset, 0.88, 0.82, 0.95)            # upper ring length / lower ring length
    p["bare"] = draw(rng, preset, 0.06, 0.03, 0.10)                   # exposed bare stalk / frond length (<= 12 %)
    p["peak"] = draw(rng, preset, 0.33, 0.28, 0.37)                   # blade widest point / blade length
    p["flare_b"] = draw(rng, preset, 2.7, 2.2, 3.4)                   # blade mid / base width taper
    p["rise_a"] = draw(rng, preset, 30.0, 22.0, 40.0)
    p["bend1_a"] = draw(rng, preset, 16.0, 12.0, 22.0)
    p["droop_a"] = draw(rng, preset, 28.0, 20.0, 40.0)
    p["rise_b"] = draw(rng, preset, 12.0, 5.0, 20.0)
    p["bend1_b"] = draw(rng, preset, 10.0, 6.0, 14.0)
    p["droop_b"] = draw(rng, preset, 46.0, 35.0, 60.0)
    p["width"] = draw(rng, preset, 0.21, 0.17, 0.26)                  # max blade width / frond length
    p["phase"] = float(rng.uniform(0, 360))
    p["coconuts"] = plain or chance(rng, 0.55 if preset == "varied" else 0.75)
    p["n_nuts"] = 3 if plain else int(rng.integers(3, 5))
    p["nut_phase"] = float(rng.uniform(0, 360))
    p["dry"] = 0 if plain else (int(rng.integers(1, 3)) if chance(rng, 0.75 if preset == "hard" else 0.25) else 0)
    p["dry_az"] = [float(rng.uniform(0, 360)) for _ in range(2)]
    p["dry_droop"] = [float(rng.uniform(45, 60)) for _ in range(2)]
    colours = {k: jitter_colour(rng, v, 0.0 if plain else 0.1) for k, v in BASE.items()}
    if not plain and chance(rng, 0.5):
        colours["frond2"] = colours["frond"]
    p["alt_rings"] = not plain and chance(rng, 0.4)
    used = ["trunk", "crown", "frond", "frond2"] + (["trunk2"] if p["alt_rings"] else []) \
        + (["coconut"] if p["coconuts"] else []) + (["dry"] if p["dry"] else [])
    if len(dict.fromkeys(colours[k] for k in used)) > 6:
        p["alt_rings"] = False
    p["colours"] = colours
    return p


def _frond_rot(direction_xz):
    """Rotation whose local z runs along (cx, 0, cz), local x along +y (the blade's width), local y its normal."""
    ez = np.array([direction_xz[0], 0.0, direction_xz[1]])
    ex = np.array([0.0, 1.0, 0.0])
    ey = np.cross(ez, ex)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = ex, ey, ez
    return m


def _cuts(n, top=1.0, axis="z", from_max=False):
    """n loopcuts spread over the first `top` share of the bounding box along `axis` (from its max end if
    from_max: a drooping blade's base is its highest point, its tip the lowest)."""
    pos = [round(top * (j + 1) / (n + 1), 4) for j in range(n)]
    if from_max:
        pos = [round(1.0 - v, 4) for v in pos[::-1]]
    return [("loopcut", {"axis": axis, "position": v}) for v in pos]


def _offset(ma, mb):
    """Phase of ring b against ring a (degrees): keeps every b copy farthest from every a copy."""
    best, best_gap = 0.0, -1.0
    for k in range(int(360 // mb)):
        gap = min(abs(((k + j * 360.0 / mb - i * 360.0 / ma) + 180.0) % 360.0 - 180.0)
                  for i in range(ma) for j in range(mb))
        if gap > best_gap + 1e-9:
            best, best_gap = float(k), gap
    return best


def _blueprint(p, budget, lv):
    H = p["H"]
    n = p["n_seg"]
    Lf = p["frond"] * H
    diag = float(np.linalg.norm([1.6 * Lf, 1.6 * Lf, H]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])

    # trunk: stacked flared segments, each bent a little further toward bend_az
    trunk_h = H - 0.14 * Lf
    d0 = snap(max(p["d0"] * H, 8 * f), 0.005)
    shrink = p["top"] ** (1.0 / max(n - 1, 1))
    hs = trunk_h / n
    step = p["bend"] / max(n - 1, 1)
    frame = np.eye(4)
    parent = None
    d = d0
    seg_h = snap(hs * 1.12, 0.01)
    for i in range(n):
        name = f"seg_{i}"
        di = snap(max(d, 6 * f), 0.005)
        if i == 0:
            local = np.eye(4)
        else:
            delta = step * p["wobble"][i]
            local = T(0, 0, seg_h - 0.12 * seg_h) @ R(0, 0, p["bend_az"]) @ R(0, delta, 0) @ R(0, 0, -p["bend_az"])
        frame = frame @ local
        bp.add(PartSpec(name, "trunk", parent, "trunk2" if (p["alt_rings"] and i % 2) else "trunk",
                        {"type": "cyl", "segments": lv["seg"], "size": [di, di, seg_h]},
                        attach="ground" if parent is None else "stack_in_flare",
                        details=[("taper", {"axis": "z", "factor": p["flare"]})] + _cuts(lv["cuts"]),
                        local=local))
        parent = name
        d = d * shrink
    top_d = snap(max(d / shrink, 6 * f), 0.005) * p["flare"]
    axis = frame @ T(0, 0, seg_h)                      # world frame at the trunk top, z along the last segment

    # plump crown hub: two clear rows of fronds + coconuts underneath
    Rh = snap(max(p["hub"] * top_d, 0.032 * H), 0.005)
    hub_h = snap(2 * Rh * 1.15, 0.005)
    zc = 0.35 * hub_h                                    # hub centre above the trunk top
    bp.add(PartSpec("crown", "crown", parent, "crown",
                    {"type": "icosphere", "subdiv": lv["hub"], "size": [snap(2 * Rh, 0.005)] * 2 + [hub_h]},
                    attach="cap_on_trunk", world=axis @ T(0, 0, zc - hub_h / 2)))

    # two frond rows at different heights: short bare stalk, inner blade widening to ~1/3, outer drooping tip
    nf = p["n_f"]
    ma, mb = nf // 2, (nf + 1) // 2
    rows = (
        ("a", ma, p["rise_a"], p["bend1_a"], p["droop_a"], zc + 0.22 * hub_h, p["upper_scale"] * Lf,
         "frond", p["phase"]),
        ("b", mb, p["rise_b"], p["bend1_b"], p["droop_b"], zc - 0.10 * hub_h, Lf,
         "frond2", p["phase"] + _offset(ma, mb)),
    )
    for ring, m, rise, bend1, droop, z, Lf_r, colour, phase in rows:
        tan = np.tan(np.pi / m)
        r_crown_z = Rh * np.sqrt(max(0.25, 1.0 - ((z - zc) / (hub_h / 2)) ** 2))
        r_in = min(max(0.42 * r_crown_z, 1.05 * 3.2 * f / (1.4 * tan)), 0.72 * Rh)
        a = np.radians(rise)
        p1 = np.radians(rise - bend1)
        b = np.radians(droop)
        da = np.array([np.cos(a), 0.0, np.sin(a)])
        u1 = np.array([np.cos(p1), 0.0, np.sin(p1)])

        # bare stalk outside crown at most p["bare"] (<= 10 % of frond length)
        L_bare = snap(p["bare"] * Lf_r, 0.01)
        L_blade = Lf_r - L_bare
        bstart_x = r_crown_z + L_bare * np.cos(a)
        sink_b = snap(max(0.03 * Lf_r, 3.5 * f), 0.005)
        L1 = snap((bstart_x - r_in) / np.cos(a) + sink_b, 0.005)
        w1 = snap(max(min(0.32 * Rh, 1.45 * r_in * tan), 3.2 * f), 0.002)
        t1 = snap(max(3.2 * f, 0.007 * Lf_r), 0.002)

        start = np.array([r_in, 0.0, z])
        pre_s = T(*start) @ _frond_rot((np.cos(a), np.sin(a)))
        ring_frame = axis @ R(0, 0, phase)
        bp.add(PartSpec(f"stalks_{ring}", "frond_stalk", "crown", colour,
                        {"type": "box", "size": [w1, t1, L1]}, attach="sunk_in_crown", pre=pre_s,
                        details=_cuts(lv["s_cuts"], 0.85, "x"),
                        arrays=[{"mode": "radial", "count": m, "axis": "z", "angle": 360}], world=ring_frame))

        bstart = start + da * (L1 - sink_b)
        L_b1 = snap(p["peak"] * L_blade, 0.01)
        bend_approx = bstart + u1 * L_b1
        rho_mid = max(float(bend_approx[0]), 0.1 * Lf_r)
        w_target = p["width"] * Lf_r
        w_mid = snap(min(w_target, 1.55 * rho_mid * tan), 0.005)
        w_base = snap(max(min(w_mid / p["flare_b"], 1.45 * bstart[0] * tan), max(1.18 * w1, 3.2 * f)), 0.005)
        if w_mid < 1.35 * w_base:
            w_mid = snap(min(1.35 * w_base, 1.55 * rho_mid * tan), 0.005)
        t2 = snap(max(3.2 * f, 0.006 * Lf_r), 0.002)
        taper_1 = round(min(max(w_mid / w_base, 1.35), 3.8), 3)
        pre_b1 = T(*bstart) @ _frond_rot((np.cos(p1), np.sin(p1)))
        b1_prim = {"type": "box", "size": [w_base, t2, L_b1]}
        b1_det = _cuts(lv["b1_cuts"], 0.9, "x") + [("taper", {"axis": "x", "factor": taper_1})]
        bp.add(PartSpec(f"blade_{ring}1", "frond_blade", f"stalks_{ring}", colour,
                        b1_prim, attach="sunk_in_stalk", pre=pre_b1,
                        details=b1_det,
                        arrays=[{"mode": "radial", "count": m, "axis": "z", "angle": 360}], world=ring_frame))

        raw_v = make(b1_prim).verts
        v_pre = raw_v @ pre_b1[:3, :3].T + pre_b1[:3, 3]
        lo_x, hi_x = v_pre[:, 0].min(), v_pre[:, 0].max()
        lo_y, hi_y = v_pre[:, 1].min(), v_pre[:, 1].max()
        lo_z, hi_z = v_pre[:, 2].min(), v_pre[:, 2].max()
        sc = 1.0 + (taper_1 - 1.0) * (v_pre[:, 0] - lo_x) / max(hi_x - lo_x, 1e-9)
        v_tap = v_pre.copy()
        v_tap[:, 1] = (lo_y + hi_y) / 2.0 + (v_pre[:, 1] - (lo_y + hi_y) / 2.0) * sc
        v_tap[:, 2] = (lo_z + hi_z) / 2.0 + (v_pre[:, 2] - (lo_z + hi_z) / 2.0) * sc
        tip_verts = v_tap[raw_v[:, 2] > 0.5 * L_b1]
        bend_pt = tip_verts.mean(axis=0)
        w_actual = float(tip_verts[:, 1].max() - tip_verts[:, 1].min())
        w2 = snap(max(0.95 * w_actual, 3.2 * f), 0.005)
        t_mid = snap(max(3.2 * f, 0.90 * t2 * taper_1), 0.002)
        sink_2 = min(0.12 * L_b1, max(0.03 * L_blade, 1.2 * t_mid))
        L_b2 = snap((1.0 - p["peak"]) * L_blade + sink_2, 0.01)
        dir_b1 = unit(bend_pt - bstart)
        b2_start = bend_pt - dir_b1 * sink_2
        pre_b2 = T(*b2_start) @ _frond_rot((np.cos(b), -np.sin(b)))
        bp.add(PartSpec(f"blade_{ring}2", "frond_blade_tip", f"blade_{ring}1", colour,
                        {"type": "cone", "segments": 4, "size": [w2, t_mid, L_b2]},
                        attach="bends_from_inner_blade", pre=pre_b2,
                        details=_cuts(lv["b2_cuts"], 0.65, "x" if droop < 45 else "z", droop >= 45),
                        arrays=[{"mode": "radial", "count": m, "axis": "z", "angle": 360}], world=ring_frame))

    nut_phase = p["phase"] + p["nut_phase"]
    if p["coconuts"]:
        k = p["n_nuts"]
        z_nut_c = zc - 0.36 * hub_h
        r_crown_nut = Rh * np.sqrt(max(0.25, 1.0 - ((z_nut_c - zc) / (hub_h / 2)) ** 2))
        rc_max = (r_crown_nut) / max(1.22 / np.sin(np.pi / k) - 0.55, 0.5)
        rc = snap(max(min(0.46 * Rh, rc_max), 0.020 * H, 3.2 * f), 0.005)
        rho_c = snap(min(max(0.5 * top_d + 0.72 * rc, 0.80 * Rh, rc * 1.22 / np.sin(np.pi / k)),
                         r_crown_nut + 0.62 * rc), 0.005)
        nut_h = snap(2.25 * rc, 0.005)
        bp.add(PartSpec("coconuts", "fruit", "crown", "coconut",
                        {"type": "icosphere", "subdiv": lv["nut"], "size": [2 * rc, 2 * rc, nut_h]},
                        attach="under_crown", pre=T(rho_c, 0, z_nut_c - nut_h / 2),
                        arrays=[{"mode": "radial", "count": k, "axis": "z", "angle": 360}],
                        world=axis @ R(0, 0, nut_phase)))

    for j in range(p["dry"]):
        Ld = snap(0.45 * Lf, 0.01)
        wd = snap(max(0.85 * p["width"] * Ld, 3.2 * f), 0.005)
        b = np.radians(p["dry_droop"][j])
        az = (nut_phase + (j + 0.5) * 360.0 / p["n_nuts"]) if p["coconuts"] else p["dry_az"][j]
        start = np.array([0.75 * Rh, 0.0, zc - 0.22 * hub_h])
        bp.add(PartSpec(f"dry_frond_{j}", "frond_dry", "crown", "dry",
                        {"type": "cone", "segments": 4, "size": [wd, snap(max(3.2 * f, 0.007 * Lf), 0.002), Ld]},
                        attach="hanging_from_crown",
                        world=axis @ R(0, 0, az) @ T(*start) @ _frond_rot((np.cos(b), -np.sin(b)))))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
