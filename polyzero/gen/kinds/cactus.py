"""cactus (nature): saguaro (ribbed column with 0-4 elbowed arms, rounded dome top, optional flowers/mound) or
barrel cactus (ribbed plump ball with a radial ring of cupped flowers on top); 0.3-5.0 m.

Tree:
- saguaro: trunk (root) -> ribs (radial array); trunk -> crown -> flower_ring;
  trunk -> arm_h_i -> elbow_i -> arm_v_i (0-4 arms; 2-arm symmetric uses part_mirror="x").
- barrel: body (root) -> ribs (radial array); body -> flower_ring (radial array, cupped extrude) -> crown_bud.

Contact & flush: ribs embed ~45 % inside the body/trunk; arm_h starts inside the trunk, elbow sits at the outer
end of arm_h, arm_v starts inside elbow; flowers sit sunk on the top dome.
"""
import numpy as np

from ..grammar import (Blueprint, GenError, PartSpec, R, T, chance, draw, feature_floor, fit_budget,
                       jitter_colour, snap, snap_angle)
from ..parts_nature_b import dmin, ensure_min_colours, limb_pose, loopcuts, unit

KIND = "cactus"
FAMILY = "nature"
BUDGETS = ("tiny", "small")
TAGS = ("array", "axisym", "hierarchy")

THEMES = {
    "saguaro": {"skin": "#3D7A42", "rib": "#2E6134", "crown": "#4F8F4E", "flower": "#F4D35E",
                "flower2": "#EE6352", "sand": "#C9A875"},
    "desert_sage": {"skin": "#4E8558", "rib": "#3B6B46", "crown": "#669E6B", "flower": "#F79AD3",
                    "flower2": "#F9DC5C", "sand": "#C49E6C"},
    "deep_olive": {"skin": "#366838", "rib": "#264F29", "crown": "#4C804A", "flower": "#FF784F",
                   "flower2": "#FFE066", "sand": "#B8976A"},
}
THEME_NAMES = ("saguaro", "desert_sage", "deep_olive")

LEVELS = [
    {"seg": 6, "rings": 4, "rib_seg": 4, "rib_rings": 3, "cuts": 0, "fl_seg": 5, "bseg": 1},
    {"seg": 8, "rings": 4, "rib_seg": 4, "rib_rings": 3, "cuts": 1, "fl_seg": 5, "bseg": 1},
    {"seg": 8, "rings": 5, "rib_seg": 5, "rib_rings": 3, "cuts": 1, "fl_seg": 5, "bseg": 1},
    {"seg": 10, "rings": 5, "rib_seg": 5, "rib_rings": 4, "cuts": 2, "fl_seg": 6, "bseg": 1},
    {"seg": 10, "rings": 6, "rib_seg": 5, "rib_rings": 4, "cuts": 2, "fl_seg": 6, "bseg": 1},
    {"seg": 12, "rings": 6, "rib_seg": 6, "rib_rings": 4, "cuts": 2, "fl_seg": 6, "bseg": 2},
    {"seg": 12, "rings": 7, "rib_seg": 6, "rib_rings": 5, "cuts": 3, "fl_seg": 7, "bseg": 2},
    {"seg": 14, "rings": 8, "rib_seg": 6, "rib_rings": 5, "cuts": 4, "fl_seg": 8, "bseg": 2},
    {"seg": 16, "rings": 9, "rib_seg": 8, "rib_rings": 6, "cuts": 5, "fl_seg": 8, "bseg": 2},
    {"seg": 16, "rings": 10, "rib_seg": 8, "rib_rings": 7, "cuts": 6, "fl_seg": 10, "bseg": 2},
    {"seg": 16, "rings": 12, "rib_seg": 10, "rib_rings": 8, "cuts": 8, "fl_seg": 12, "bseg": 2},
]
START = {"tiny": 1, "small": 3}
MAX_PARTS = {"tiny": 12, "small": 24}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    p["species"] = "barrel" if chance(rng, 0.36 if plain else 0.40) else "saguaro"
    if p["species"] == "barrel":
        p["H"] = snap(draw(rng, preset, 0.55, 0.30, 1.15), 0.01)
        p["aspect"] = draw(rng, preset, 1.10, 0.85, 1.45)         # width / height
        p["n_ribs"] = draw_int_local(rng, plain, 8, 6, 10)
        p["n_flowers"] = draw_int_local(rng, plain, 6, 4, 7)
        p["centre_bud"] = True if plain else chance(rng, 0.70)
    else:
        p["H"] = snap(draw(rng, preset, 2.8, 1.1, 5.0), 0.01)
        p["slender"] = draw(rng, preset, 0.14, 0.11, 0.20)       # trunk diameter / H
        p["taper"] = round(draw(rng, preset, 0.92, 0.82, 1.04), 3)
        max_arms = 2 if budget == "tiny" else 4
        if plain:
            p["n_arms"] = 2
        else:
            # ~18 % 0-arm saguaro (axisym), else 1..max_arms
            p["n_arms"] = 0 if chance(rng, 0.18) else int(rng.integers(1, max_arms + 1))
        p["sym_arms"] = (p["n_arms"] == 2) and (plain or chance(rng, 0.45))
        p["ribs"] = (budget == "small") or (p["n_arms"] <= 1)
        p["n_ribs"] = draw_int_local(rng, plain, 6, 5, 8)
        p["arm_z"] = [float(rng.uniform(0.36, 0.64)) for _ in range(4)]
        p["arm_reach"] = [float(rng.uniform(0.14, 0.24)) for _ in range(4)]   # x H
        p["arm_up"] = [float(rng.uniform(0.18, 0.34)) for _ in range(4)]      # vertical part x H
        p["arm_tilt"] = [float(rng.uniform(6.0, 18.0)) for _ in range(4)]     # upward slant on horizontal stub
        p["arm_d"] = [float(rng.uniform(0.68, 0.82)) for _ in range(4)]       # x trunk_d
        p["phase"] = snap_angle(float(rng.uniform(0, 360)))
        p["arm_az"] = [float(rng.uniform(-22, 22)) for _ in range(4)]
        p["flowers"] = plain or chance(rng, 0.70 if preset == "hard" else 0.55)
        p["n_flowers"] = int(rng.integers(4, 7))
        p["mound"] = (not plain) and chance(rng, 0.35) and (budget == "small" or p["n_arms"] <= 1)

    p["fl_phase"] = snap_angle(float(rng.uniform(0, 360)))
    theme = "saguaro" if plain else THEME_NAMES[int(rng.integers(0, len(THEME_NAMES)))]
    jit = 0.0 if plain else 0.08
    p["colours"] = {k: jitter_colour(rng, v, jit) for k, v in THEMES[theme].items()}
    return p


def draw_int_local(rng, plain, canon, lo, hi):
    return canon if plain else int(rng.integers(lo, hi + 1))


def _flower_part(bp, name, parent, colour, fl_w, fl_h, fl_seg, pose=None, pre=None, count=None, world=None):
    """Cupped blossom using extrude + inset on the top face."""
    prim = {"type": "cyl", "segments": fl_seg, "size": [fl_w, fl_w, fl_h]}
    det = [("taper", {"axis": "z", "factor": 1.35}),
           ("extrude", {"faces": "top", "distance": round(0.45 * fl_h, 4), "inset": round(0.16 * fl_w, 4)})]
    if count is not None:
        bp.add(PartSpec(name, "flower", parent, colour, prim, attach="on_cactus_top",
                        pre=pre, arrays=[{"mode": "radial", "count": count, "axis": "z", "angle": 360}],
                        world=world))
    else:
        bp.add(PartSpec(name, "flower", parent, colour, prim, attach="on_cactus_top",
                        details=det, world=pose))


def _barrel(p, budget, lv):
    H = p["H"]
    W = snap(H * p["aspect"], 0.005)
    diag = float(np.linalg.norm([W, W, H]))
    f = feature_floor(diag)
    feat = f / 3.0
    bp = Blueprint(KIND, budget, p["colours"])

    # plump ribbed barrel body
    body_d = snap(max(W, dmin(lv["seg"], feat) * 2.0), 0.005)
    body_h = snap(max(H * 0.88, 5.0 * f), 0.005)
    bp.add(PartSpec("body", "cactus_body", None, "skin",
                    {"type": "uvsphere", "segments": lv["seg"], "rings": lv["rings"], "size": [body_d, body_d, body_h]},
                    attach="ground", world=np.eye(4)))

    # radial array of vertical ribs tucked cleanly onto the barrel silhouette (never below ground)
    m = p["n_ribs"]
    r_mid = 0.5 * body_d
    rib_w = snap(max(min(0.24 * body_d, 1.35 * r_mid * np.sin(np.pi / m)), dmin(lv["rib_seg"], feat)), 0.004)
    rib_d = snap(max(0.15 * body_d, 3.0 * f), 0.004)
    rib_h = snap(max(0.72 * body_h, 4.0 * f), 0.005)
    rho = 0.5 * body_d - 0.18 * rib_d
    pre_rib = T(rho, 0.0, 0.52 * body_h - 0.5 * rib_h)
    bp.add(PartSpec("ribs", "ribs", "body", "rib",
                    {"type": "uvsphere", "segments": lv["rib_seg"], "rings": lv["rib_rings"],
                     "size": [rib_d, rib_w, rib_h]},
                    attach="around_barrel", pre=pre_rib,
                    arrays=[{"mode": "radial", "count": m, "axis": "z", "angle": 360}],
                    world=R(0, 0, p["fl_phase"])))

    # top crown pad so flowers sit cleanly and add a subtle colour ring
    crown_d = snap(max(0.42 * body_d, dmin(lv["seg"], feat)), 0.005)
    crown_h = snap(max(0.12 * body_h, 2.8 * f), 0.005)
    z_crown = body_h - 0.62 * crown_h
    bp.add(PartSpec("crown", "crown", "body", "crown",
                    {"type": "cyl", "segments": lv["seg"], "size": [crown_d, crown_d, crown_h]},
                    attach="on_barrel_top",
                    details=[("taper", {"axis": "z", "factor": 0.78})],
                    world=T(0, 0, z_crown)))

    # radial ring of open cupped flowers on the upper rim (array + pre_xform + small_colour)
    nf = p["n_flowers"]
    r_fl = 0.23 * body_d
    fl_w = snap(max(min(0.17 * body_d, 1.25 * r_fl * np.sin(np.pi / nf)), dmin(lv["fl_seg"], feat)), 0.004)
    fl_h = snap(max(0.14 * body_h, 2.8 * f), 0.004)
    z_fl = body_h * (0.5 + 0.5 * np.sqrt(max(0.15, 1.0 - (2 * r_fl / body_d) ** 2))) - 0.35 * fl_h
    tilt_fl = float(np.degrees(np.arctan2(2 * r_fl / body_d,
                                          np.sqrt(max(0.15, 1.0 - (2 * r_fl / body_d) ** 2)))))
    pre_fl = T(r_fl, 0.0, z_fl) @ R(0, tilt_fl, 0)
    bp.add(PartSpec("flowers", "flower", "body", "flower",
                    {"type": "cyl", "segments": lv["fl_seg"], "size": [fl_w, fl_w, fl_h]},
                    attach="crown_ring", pre=pre_fl,
                    details=[("taper", {"axis": "z", "factor": 1.48})],
                    arrays=[{"mode": "radial", "count": nf, "axis": "z", "angle": 360}],
                    world=R(0, 0, p["fl_phase"])))

    if p["centre_bud"]:
        bud_w = snap(max(0.95 * fl_w, dmin(lv["fl_seg"], feat)), 0.004)
        bud_h = snap(max(1.1 * fl_h, 3.0 * f), 0.004)
        _flower_part(bp, "flower_centre", "crown", "flower2", bud_w, bud_h, lv["fl_seg"],
                     pose=T(0, 0, z_crown + 0.65 * crown_h))

    ensure_min_colours(bp, ("skin", "rib", "flower", "flower2", "crown"))
    return bp


def _saguaro(p, budget, lv):
    H = p["H"]
    td = snap(max(p["slender"] * H, 0.14), 0.005)
    diag = float(np.linalg.norm([0.7 * H, 0.7 * H, H]))
    f = feature_floor(diag)
    feat = f / 3.0
    bp = Blueprint(KIND, budget, p["colours"])
    max_p = MAX_PARTS[budget]
    used = 0

    td = snap(max(td, dmin(lv["seg"], feat) * 1.4), 0.005)
    crown_h = snap(max(0.85 * td * p["taper"], 3.0 * f), 0.005)
    trunk_h = snap(max(H - 0.55 * crown_h, 6.0 * f), 0.01)

    trunk_det = []
    if abs(p["taper"] - 1.0) >= 0.03:
        trunk_det.append(("taper", {"axis": "z", "factor": p["taper"]}))
    trunk_det += loopcuts(max(lv["cuts"], 2), 0.10, 0.90)
    bp.add(PartSpec("trunk", "trunk", None, "skin",
                    {"type": "cyl", "segments": lv["seg"], "size": [td, td, trunk_h]},
                    attach="ground", details=trunk_det, world=np.eye(4)))
    used += 1

    # rounded top crown dome
    top_d = snap(max(td * p["taper"], dmin(lv["seg"], feat)), 0.005)
    z_crown = trunk_h - 0.52 * crown_h
    bp.add(PartSpec("crown", "crown", "trunk", "skin",
                    {"type": "uvsphere", "segments": lv["seg"], "rings": max(4, lv["rings"] - 1),
                     "size": [top_d, top_d, crown_h]},
                    attach="on_trunk_top", world=T(0, 0, z_crown)))
    used += 1

    # vertical ribs along the trunk
    if p["ribs"] and used < max_p:
        m = p["n_ribs"]
        r_mid = 0.5 * td * min(1.0, p["taper"])
        rib_w = snap(max(min(0.22 * td, 1.25 * r_mid * np.sin(np.pi / m)), dmin(lv["rib_seg"], feat)), 0.004)
        rib_d = snap(max(0.18 * td, 3.0 * f), 0.004)
        rib_h = snap(max(0.86 * trunk_h, 4.0 * f), 0.005)
        rho = 0.5 * td * (1.0 + 0.5 * (p["taper"] - 1.0)) - 0.25 * rib_d
        rib_det = [("taper", {"axis": "z", "factor": p["taper"]})] if abs(p["taper"] - 1.0) >= 0.03 else []
        rib_det += loopcuts(max(lv["cuts"], 2), 0.15, 0.85)
        bp.add(PartSpec("ribs", "ribs", "trunk", "rib",
                        {"type": "cyl", "segments": lv["rib_seg"], "size": [rib_d, rib_w, rib_h]},
                        attach="along_trunk",
                        pre=T(rho, 0.0, 0.06 * trunk_h),
                        details=rib_det,
                        arrays=[{"mode": "radial", "count": m, "axis": "z", "angle": 360}],
                        world=np.eye(4)))
        used += 1

    # elbowed arms (0-4)
    n_arms = p["n_arms"]
    if p["sym_arms"] and n_arms == 2 and used + 3 <= max_p:
        # symmetric pair along +-X using part_mirror="x"
        z_a = p["arm_z"][0] * trunk_h
        r_a = 0.5 * td * (1.0 + (p["taper"] - 1.0) * (z_a / trunk_h))
        ad = snap(max(p["arm_d"][0] * td, dmin(lv["seg"], feat) * 1.15), 0.005)
        L_h = snap(max(p["arm_reach"][0] * H, 1.5 * ad), 0.005)
        L_v = snap(max(p["arm_up"][0] * H, 1.6 * ad), 0.005)
        tilt = np.radians(p["arm_tilt"][0])
        dir_h = np.array([np.cos(tilt), 0.0, np.sin(tilt)])
        # keep mirrored arm strictly on x > 0 so arm_h_0 and arm_h_0.mirror_x never overlap at x = 0
        x_in = max(0.30 * r_a, 0.55 * ad * float(np.sin(tilt)) + 0.01)
        x_in = min(x_in, 0.65 * r_a)
        start_h = np.array([x_in, 0.0, z_a])
        L_h_full = snap(L_h + (r_a - x_in), 0.005)
        elbow_pt = start_h + dir_h * L_h_full
        bp.add(PartSpec("arm_h_0", "arm_horiz", "trunk", "skin",
                        {"type": "cyl", "segments": lv["seg"], "size": [ad, ad, L_h_full]},
                        attach="from_trunk", details=loopcuts(min(lv["cuts"], 2), 0.25, 0.8),
                        world=limb_pose(start_h, dir_h, 0.0), part_mirror="x"))
        ad_v = snap(max(0.90 * ad, dmin(lv["seg"], feat)), 0.005)
        bp.add(PartSpec("arm_elbow_0", "elbow", "arm_h_0", "skin",
                        {"type": "uvsphere", "segments": lv["seg"], "rings": max(3, lv["rings"] // 2),
                         "size": [1.06 * ad, 1.06 * ad, 1.06 * ad]},
                        attach="elbow_joint", world=T(*elbow_pt) @ T(0, 0, -0.53 * ad), part_mirror="x"))
        v_sink = 0.25 * ad
        v_det = loopcuts(min(lv["cuts"], 3), 0.18, 0.85)
        bw = round(max(0.005, min(0.24 * ad_v, 0.16 * L_v)), 4)
        v_det.append(("bevel", {"edges": "top_ring", "width": bw, "segments": lv["bseg"]}))
        bp.add(PartSpec("arm_v_0", "arm_vert", "arm_elbow_0", "skin",
                        {"type": "cyl", "segments": lv["seg"], "size": [ad_v, ad_v, snap(L_v + v_sink, 0.005)]},
                        attach="from_elbow", details=v_det,
                        world=T(*(elbow_pt - np.array([0.0, 0.0, v_sink]))), part_mirror="x"))
        used += 3
    else:
        for i in range(n_arms):
            if used + 3 > max_p:
                break
            z_a = p["arm_z"][i] * trunk_h
            # spread azimuths nicely so arms don't collide
            az = p["phase"] + i * (360.0 / max(n_arms, 1)) + p["arm_az"][i]
            r_a = 0.5 * td * (1.0 + (p["taper"] - 1.0) * (z_a / trunk_h))
            ad = snap(max(p["arm_d"][i] * td, dmin(lv["seg"], feat) * 1.15), 0.005)
            L_h = snap(max(p["arm_reach"][i] * H, 1.5 * ad), 0.005)
            L_v = snap(max(p["arm_up"][i] * H, 1.6 * ad), 0.005)
            a_rad = np.radians(az)
            tilt = np.radians(p["arm_tilt"][i])
            dir_h = np.array([np.cos(tilt) * np.cos(a_rad), np.cos(tilt) * np.sin(a_rad), np.sin(tilt)])
            base_h = np.array([0.0, 0.0, z_a])
            sink_h = 0.35 * r_a
            elbow_pt = base_h + dir_h * (L_h - sink_h)
            bp.add(PartSpec(f"arm_h_{i}", "arm_horiz", "trunk", "skin",
                            {"type": "cyl", "segments": lv["seg"], "size": [ad, ad, L_h]},
                            attach="from_trunk", details=loopcuts(min(lv["cuts"], 2), 0.25, 0.8),
                            world=limb_pose(base_h, dir_h, sink_h)))
            ad_v = snap(max(0.90 * ad, dmin(lv["seg"], feat)), 0.005)
            bp.add(PartSpec(f"arm_elbow_{i}", "elbow", f"arm_h_{i}", "skin",
                            {"type": "uvsphere", "segments": lv["seg"], "rings": max(3, lv["rings"] // 2),
                             "size": [1.06 * ad, 1.06 * ad, 1.06 * ad]},
                            attach="elbow_joint", world=T(*elbow_pt) @ T(0, 0, -0.53 * ad)))
            v_sink = 0.25 * ad
            v_det = loopcuts(min(lv["cuts"], 3), 0.18, 0.85)
            bw = round(max(0.005, min(0.24 * ad_v, 0.16 * L_v)), 4)
            v_det.append(("bevel", {"edges": "top_ring", "width": bw, "segments": lv["bseg"]}))
            bp.add(PartSpec(f"arm_v_{i}", "arm_vert", f"arm_elbow_{i}", "skin",
                            {"type": "cyl", "segments": lv["seg"], "size": [ad_v, ad_v, snap(L_v + v_sink, 0.005)]},
                            attach="from_elbow", details=v_det,
                            world=T(*(elbow_pt - np.array([0.0, 0.0, v_sink])))))
            used += 3

    # crown flowers on top (gives hierarchy depth 2 + radial_array + small_colour)
    if p["flowers"] and used < max_p:
        nf = p["n_flowers"]
        r_fl = 0.28 * top_d
        fl_w = snap(max(min(0.32 * top_d, 1.25 * r_fl * np.sin(np.pi / nf)), dmin(lv["fl_seg"], feat)), 0.004)
        fl_h = snap(max(0.45 * crown_h, 2.8 * f), 0.004)
        z_fl = z_crown + 0.5 * crown_h + 0.5 * crown_h * np.sqrt(max(0.2, 1.0 - (2 * r_fl / top_d) ** 2)) - 0.35 * fl_h
        tilt_fl = float(np.degrees(np.arctan2(2 * r_fl / top_d,
                                              np.sqrt(max(0.2, 1.0 - (2 * r_fl / top_d) ** 2)))))
        bp.add(PartSpec("flowers", "flower", "crown", "flower",
                        {"type": "cyl", "segments": lv["fl_seg"], "size": [fl_w, fl_w, fl_h]},
                        attach="on_crown", pre=T(r_fl, 0.0, z_fl - z_crown) @ R(0, tilt_fl, 0),
                        details=[("taper", {"axis": "z", "factor": 1.45})],
                        arrays=[{"mode": "radial", "count": nf, "axis": "z", "angle": 360}],
                        world=T(0, 0, z_crown) @ R(0, 0, p["fl_phase"])))
        used += 1
        if used < max_p:
            _flower_part(bp, "flower_top", "crown", "flower2", snap(1.1 * fl_w, 0.004), snap(1.15 * fl_h, 0.004),
                         lv["fl_seg"], pose=T(0, 0, z_crown + 0.88 * crown_h))
            used += 1

    if p["mound"] and used < max_p:
        mr = snap(max(1.3 * td, 4.0 * f), 0.005)
        mh = snap(max(0.22 * mr, 2.8 * f), 0.005)
        bp.add(PartSpec("sand_base", "mound", "trunk", "sand",
                        {"type": "icosphere", "subdiv": 1, "size": [2 * mr, snap(1.8 * mr, 0.005), mh]},
                        attach="at_foot", world=R(0, 0, p["phase"])))

    ensure_min_colours(bp, ("skin", "rib", "crown", "flower", "flower2", "sand"))
    return bp


def _blueprint(p, budget, lv):
    if p["species"] == "barrel":
        return _barrel(p, budget, lv)
    return _saguaro(p, budget, lv)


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
