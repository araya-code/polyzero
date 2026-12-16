"""potion_bottle (medieval_fantasy): glass potion bottle 0.1-0.4 m tall with round, square or conical body,
varied body/neck proportions, flanged lip, cork or faceted stopper, optional parchment label band, neck collar
and small wire stand.

Tree: [stand_base -> stand_posts -> stand_ring ->] body -> {label, neck -> {neck_ring, lip -> stopper_stem -> stopper_head | cork}}.
Flush rule: every stacked piece is either sunk cleanly or stacked with distinct outer diameters so no two parts
share a face plane. Minimum feature sizes guard against slivers even at 0.1 m height.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, feature_floor, fit_budget, snap
from ..parts_medieval_b import ball_res, cuts, distinct, fit, palette, rz, torus_thickness, unique_colour

KIND = "potion_bottle"
FAMILY = "medieval_fantasy"
BUDGETS = ("tiny",)
TAGS = ("axisym", "hierarchy")

BASE = {
    "glass": "#2B6CB0",
    "cork": "#A87C4F",
    "label": "#E8DCC2",
    "metal": "#6E737D",
    "seal": "#B83232",
    "stopper": "#E6EEF8",
}
GLASSES = ("#B83232", "#2F855A", "#2B6CB0", "#6B46C1", "#D69E2E", "#2C7A7B", "#C05621")
METALS = ("#6E737D", "#8B6F47", "#3A3F4B", "#9B7B46")
SEALS = ("#B83232", "#D9A93B", "#2F855A", "#6B46C1")

LEVELS = [
    {"seg": 6, "neck_seg": 6, "ring_seg": 6, "ball": (6, 4), "cuts": 0, "bevel": 0},
    {"seg": 8, "neck_seg": 6, "ring_seg": 8, "ball": (8, 4), "cuts": 0, "bevel": 1},
    {"seg": 10, "neck_seg": 8, "ring_seg": 8, "ball": (10, 5), "cuts": 1, "bevel": 1},
    {"seg": 12, "neck_seg": 8, "ring_seg": 10, "ball": (12, 6), "cuts": 2, "bevel": 1},
    {"seg": 14, "neck_seg": 10, "ring_seg": 12, "ball": (14, 7), "cuts": 3, "bevel": 2},
    {"seg": 16, "neck_seg": 12, "ring_seg": 12, "ball": (16, 8), "cuts": 4, "bevel": 2},
    {"seg": 16, "neck_seg": 12, "ring_seg": 16, "ball": (16, 10), "cuts": 6, "bevel": 2},
]
START = {"tiny": 2}


def _params(rng, budget, preset):
    p = {}
    p["H"] = snap(draw(rng, preset, 0.24, 0.14, 0.40), 0.005)
    if preset == "plain":
        p["shape"] = str(rng.choice(["round", "conical"]))
    elif preset == "hard":
        p["shape"] = str(rng.choice(["round", "conical", "square"], p=[0.45, 0.35, 0.20]))
    else:
        p["shape"] = str(rng.choice(["round", "conical", "square"], p=[0.40, 0.30, 0.30]))
    p["round_style"] = "sphere" if (p["shape"] == "round" and (preset == "plain" or chance(rng, 0.65))) else "cyl"
    p["hb_frac"] = draw(rng, preset, 0.56, 0.38, 0.72)
    p["aspect"] = draw(rng, preset, 0.85, 0.50, 1.35)
    p["sq_ratio"] = 1.0 if preset == "plain" else draw(rng, preset, 0.85, 0.70, 1.0)
    p["taper"] = draw(rng, preset, 0.40, 0.30, 0.55)
    p["dn_frac"] = draw(rng, preset, 0.34, 0.24, 0.50)
    p["stopper_style"] = "cork" if preset == "plain" else str(rng.choice(["cork", "gem", "disc"]))
    p["stand"] = False if (preset == "plain" or p["shape"] == "square") else chance(rng, 0.35 if preset == "varied" else 0.30)
    if p["stand"]:
        p["H"] = max(p["H"], 0.20)  # enough scale so wire legs stay well above sliver floor
    p["n_legs"] = 4 if (preset == "hard" and chance(rng, 0.65)) else int(rng.choice([3, 4]))
    p["label"] = True if preset == "plain" else chance(rng, 0.60 if preset == "varied" else 0.45)
    p["neck_ring"] = False if preset == "plain" else (True if preset == "hard" else chance(rng, 0.50))

    c = palette(rng, BASE, preset, 0.08)
    if preset != "plain":
        c["glass"] = palette(rng, {"g": str(rng.choice(GLASSES))}, preset, 0.08)["g"]
        c["metal"] = palette(rng, {"m": str(rng.choice(METALS))}, preset, 0.06)["m"]
        c["seal"] = palette(rng, {"s": str(rng.choice(SEALS))}, preset, 0.06)["s"]
        c["stopper"] = c["glass"] if chance(rng, 0.4) else c["stopper"]
    if c["seal"] in (c["glass"], c["cork"], c["label"]):
        unique_colour(c, "seal", ["glass", "cork", "label", "metal"], BASE["seal"])
    if c["cork"] == c["glass"]:
        c["cork"] = BASE["cork"]
    if c["label"] == c["glass"]:
        c["label"] = BASE["label"]
    used = ["glass", "cork" if p["stopper_style"] == "cork" else "stopper"]
    if p["label"]:
        used.append("label")
    if p["stand"]:
        used.append("metal")
    if p["neck_ring"]:
        used.append("seal")
    if not p["neck_ring"]:
        if distinct(c, used) < 3:
            p["neck_ring"] = True
            used.append("seal")
            unique_colour(c, "seal", used, BASE["seal"])
    if distinct(c, used) < 3:
        if not p["label"]:
            p["label"] = True
            used.append("label")
            unique_colour(c, "label", used, BASE["label"])
        elif p["stopper_style"] != "cork":
            unique_colour(c, "stopper", used, BASE["stopper"])
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    H = p["H"]
    hb_target = p["hb_frac"] * H
    D = snap(max(min(p["aspect"] * hb_target, 0.85 * H), 0.055), 0.002)
    if p["shape"] == "round" and p["round_style"] == "sphere":
        hb = snap(max(min(hb_target, 1.3 * D), 0.05), 0.002)
    else:
        hb = snap(max(hb_target, 0.05), 0.002)
    diag = float(np.linalg.norm([D, D, H]))
    # Guard against Judge sliver threshold (max(2*weld, 0.001*diag) = 0.004 m) with >= 1.6x safety margin
    jf = max(0.004, 0.001 * diag)
    sf = max(0.0065, 1.65 * jf)
    f_geom = feature_floor(diag)

    bp = Blueprint(KIND, budget, p["colours"])

    # Wire stand (optional, for round/conical flasks) ---------------------------------------------------------------
    z_body = 0.0
    parent_body = None
    if p["stand"]:
        dw = snap(max(0.032 * H, sf), 0.001)
        z_lift = snap(max(0.11 * H, 2.5 * dw), 0.002)
        if p["shape"] == "round" and p["round_style"] == "sphere":
            z_rel = 0.30
            D_at_ring = D * float(np.sqrt(max(0.1, 1.0 - (2.0 * (z_rel - 0.5)) ** 2)))
        elif p["shape"] == "conical":
            z_rel = 0.14
            D_at_ring = D * (1.0 + (p["taper"] - 1.0) * z_rel)
        else:
            z_rel = 0.14
            D_at_ring = D
        D_ring = snap(D_at_ring + 1.3 * dw, 0.002)
        D_base = snap(max(1.12 * D_ring, D_ring + 2.2 * dw), 0.002)
        r_ring = 0.5 * D_ring - 0.5 * dw
        r_base = 0.5 * D_base - 0.5 * dw
        z_ring = z_lift + z_rel * hb
        thk_base = round(float(np.clip(dw / D_base, 0.06, 0.42)), 4)
        thk_ring = round(float(np.clip(dw / D_ring, 0.06, 0.42)), 4)
        bp.add(PartSpec("stand_base", "stand", None, "metal",
                        {"type": "torus", "segments": lv["ring_seg"], "minor_segments": 4,
                         "thickness": thk_base, "size": [D_base, D_base, dw]},
                        attach="ground", world=np.eye(4)))
        dx, dz = r_ring - r_base, z_ring + 0.5 * dw - 0.5 * dw
        L_post = round(float(np.hypot(dx, dz)), 4)
        ang = float(np.degrees(np.arctan2(dx, dz)))
        bp.add(PartSpec("stand_posts", "stand", "stand_base", "metal",
                        {"type": "cyl", "segments": 6, "size": [dw, dw, L_post]},
                        attach="from_base_to_ring",
                        pre=T(r_base, 0, 0.5 * dw) @ R(0, ang, 0),
                        arrays=[{"mode": "radial", "count": p["n_legs"], "axis": "z", "angle": 360}],
                        world=rz(45.0 if p["n_legs"] == 4 else 0.0)))
        bp.add(PartSpec("stand_ring", "stand", "stand_posts", "metal",
                        {"type": "torus", "segments": lv["ring_seg"], "minor_segments": 6,
                         "thickness": thk_ring, "size": [D_ring, D_ring, dw]},
                        attach="on_posts", world=T(0, 0, z_ring)))
        z_body = z_lift
        parent_body = "stand_ring"

    # Body ---------------------------------------------------------------------------------------------------------
    dn = snap(max(p["dn_frac"] * D, 2.2 * sf), 0.002)
    if p["shape"] == "round" and p["round_style"] == "sphere":
        bs, br = ball_res(D, lv["ball"][0], lv["ball"][1], max(sf, 0.5 * f_geom))
        bprim = {"type": "uvsphere", "segments": bs, "rings": br, "size": [D, D, hb]}
        bdet = []
        r_neck = 0.5 * dn
        inner = max(0.0, 1.0 - (2.0 * r_neck / D) ** 2)
        z_neck_join = z_body + 0.5 * hb + 0.45 * hb * float(np.sqrt(inner)) * float(np.cos(np.pi / bs))
        z_neck_sink = z_body + 0.62 * hb
        top_D = D * 0.7
    elif p["shape"] == "round":
        bprim = {"type": "cyl", "segments": lv["seg"], "size": [D, D, hb]}
        bdet = []
        bw = fit(max(sf, 0.14 * D), min(D, hb), max(sf, 0.5 * f_geom))
        if lv["bevel"] and bw:
            bdet.append(("bevel", {"edges": "top_ring", "width": bw, "segments": lv["bevel"]}))
        bdet += cuts("z", min(lv["cuts"], 2), 0.15, 0.75)
        z_neck_join = z_body + hb
        z_neck_sink = z_neck_join - max(0.010, 0.18 * hb)
        top_D = D - (2.0 * bw if (lv["bevel"] and bw) else 0.0)
    elif p["shape"] == "conical":
        bprim = {"type": "cyl", "segments": lv["seg"], "size": [D, D, hb]}
        bdet = [("taper", {"axis": "z", "factor": round(p["taper"], 4)})]
        bw = fit(max(sf, 0.08 * D), min(D * p["taper"], hb), max(sf, 0.5 * f_geom))
        if lv["bevel"] and bw:
            bdet.append(("bevel", {"edges": "bottom_ring", "width": bw, "segments": 1}))
        bdet += cuts("z", min(lv["cuts"], 2), 0.20, 0.80)
        z_neck_join = z_body + hb
        z_neck_sink = z_neck_join - max(0.010, 0.18 * hb)
        top_D = D * p["taper"]
    else:
        Dy = snap(max(p["sq_ratio"] * D, 2.2 * sf), 0.002)
        bprim = {"type": "box", "size": [D, Dy, hb]}
        bdet = []
        bw = fit(max(sf, 0.10 * min(D, Dy)), min(D, Dy, hb), max(sf, 0.5 * f_geom))
        if lv["bevel"] and bw:
            bdet.append(("bevel", {"edges": "all", "width": bw, "segments": 1}))
        z_neck_join = z_body + hb
        z_neck_sink = z_neck_join - max(0.010, 0.18 * hb)
        top_D = min(D, Dy) - (2.0 * bw if (lv["bevel"] and bw) else 0.0)

    dn = min(dn, snap(0.75 * top_D, 0.002, low=2.0 * sf))
    bp.add(PartSpec("body", "body", parent_body, "glass", bprim,
                    attach="in_stand" if parent_body else "ground",
                    details=bdet, world=T(0, 0, z_body)))

    # Label band (optional) ----------------------------------------------------------------------------------------
    if p["label"]:
        t_lbl = snap(max(0.004, 0.04 * D), 0.001)
        if p["shape"] == "conical":
            z0_l = z_body + 0.28 * hb
            z1_l = z_body + 0.68 * hb
            hl = round(z1_l - z0_l, 4)
            d0 = D * (1.0 + (p["taper"] - 1.0) * 0.28) + 2.0 * t_lbl
            d1 = D * (1.0 + (p["taper"] - 1.0) * 0.68) + 2.0 * t_lbl
            bp.add(PartSpec("label", "label", "body", "label",
                            {"type": "cyl", "segments": lv["seg"], "size": [round(d0, 4), round(d0, 4), hl]},
                            attach="around_body",
                            details=[("taper", {"axis": "z", "factor": round(d1 / d0, 4)})],
                            world=T(0, 0, z0_l)))
        elif p["shape"] == "square":
            hl = snap(0.42 * hb, 0.002, low=sf)
            zl = z_body + 0.28 * hb
            bp.add(PartSpec("label", "label", "body", "label",
                            {"type": "box", "size": [round(D + 2.0 * t_lbl, 4), round(Dy + 2.0 * t_lbl, 4), hl]},
                            attach="around_body", world=T(0, 0, zl)))
        elif p["round_style"] != "sphere":
            hl = snap(0.42 * hb, 0.002, low=sf)
            zl = z_body + 0.28 * hb
            bp.add(PartSpec("label", "label", "body", "label",
                            {"type": "cyl", "segments": lv["seg"], "size": [round(D + 2.0 * t_lbl, 4), round(D + 2.0 * t_lbl, 4), hl]},
                            attach="around_body", world=T(0, 0, zl)))
        else:
            # Equatorial belt on spherical bottle
            hl = snap(0.24 * hb, 0.002, low=sf)
            zl = z_body + 0.5 * hb - 0.5 * hl
            bp.add(PartSpec("label", "label", "body", "label",
                            {"type": "cyl", "segments": lv["seg"], "size": [round(D + 2.0 * t_lbl, 4), round(D + 2.0 * t_lbl, 4), hl]},
                            attach="around_body", world=T(0, 0, zl)))

    # Neck ---------------------------------------------------------------------------------------------------------
    z_stopper_base = z_body + hb + max(0.028 * H, 0.14 * (H - hb), 0.025 if p["neck_ring"] else 0.016)
    z_neck_top = max(z_neck_join + max(0.024 if p["neck_ring"] else 0.015, 0.12 * H), z_stopper_base)
    hn = round(z_neck_top - z_neck_sink, 4)
    bp.add(PartSpec("neck", "neck", "body", "glass",
                    {"type": "cyl", "segments": lv["neck_seg"], "size": [dn, dn, hn]},
                    attach="on_body_top",
                    details=cuts("z", min(lv["cuts"], 2), 0.25, 0.75),
                    world=T(0, 0, z_neck_sink)))

    # Optional small-colour neck ring ------------------------------------------------------------------------------
    if p["neck_ring"]:
        dr = snap(dn + max(0.008, 0.25 * dn), 0.001)
        hr = snap(max(0.007, 0.14 * (z_neck_top - z_neck_join)), 0.001)
        zr = min(z_neck_join + 0.30 * (z_neck_top - z_neck_join), z_neck_top - hr - 0.006)
        zr = max(zr, z_neck_join + 0.002)
        bp.add(PartSpec("neck_ring", "collar", "neck", "seal",
                        {"type": "cyl", "segments": lv["neck_seg"], "size": [dr, dr, hr]},
                        attach="around_neck", world=T(0, 0, zr)))

    # Lip ----------------------------------------------------------------------------------------------------------
    d_lip = snap(max(1.32 * dn, dn + 0.010), 0.002)
    h_lip = snap(max(0.010, 0.055 * H), 0.002)
    z_lip = z_neck_top - 0.45 * h_lip
    ldet = []
    lw = fit(max(0.004, 0.18 * h_lip), min(d_lip, h_lip), sf)
    if lv["bevel"] and lw:
        ldet.append(("bevel", {"edges": "top_ring", "width": lw, "segments": 1}))
    bp.add(PartSpec("lip", "lip", "neck", "glass",
                    {"type": "cyl", "segments": lv["neck_seg"], "size": [d_lip, d_lip, h_lip]},
                    attach="on_neck_top", details=ldet, world=T(0, 0, z_lip)))
    z_lip_top = z_lip + h_lip

    # Cork or Stopper ----------------------------------------------------------------------------------------------
    d_plug = snap(max(0.72 * dn, 1.5 * sf), 0.002)
    z_plug_sink = z_lip_top - max(0.005, 0.35 * h_lip)
    if p["stopper_style"] == "cork":
        hc = snap(max(0.020, 0.12 * H), 0.002)
        bp.add(PartSpec("cork", "stopper", "lip", "cork",
                        {"type": "cyl", "segments": lv["neck_seg"], "size": [d_plug, d_plug, hc]},
                        attach="in_lip",
                        details=[("taper", {"axis": "z", "factor": 1.25})],
                        world=T(0, 0, z_plug_sink)))
    elif p["stopper_style"] == "gem":
        h_stem = snap(max(0.012, 0.06 * H), 0.002)
        bp.add(PartSpec("stopper_stem", "stopper", "lip", "stopper",
                        {"type": "cyl", "segments": lv["neck_seg"], "size": [d_plug, d_plug, h_stem]},
                        attach="in_lip", world=T(0, 0, z_plug_sink)))
        d_gem = snap(max(1.55 * d_plug, 2.2 * sf), 0.002)
        h_gem = snap(1.15 * d_gem, 0.002)
        gs, gr = ball_res(d_gem, max(6, lv["seg"] // 2), max(4, lv["ball"][1] // 2), max(sf, 0.5 * f_geom))
        bp.add(PartSpec("stopper_head", "finial", "stopper_stem", "stopper",
                        {"type": "uvsphere", "segments": gs, "rings": gr, "size": [d_gem, d_gem, h_gem]},
                        attach="on_stopper_stem",
                        world=T(0, 0, z_plug_sink + h_stem - 0.15 * h_gem)))
    else:
        h_stem = snap(max(0.012, 0.06 * H), 0.002)
        bp.add(PartSpec("stopper_stem", "stopper", "lip", "stopper",
                        {"type": "cyl", "segments": lv["neck_seg"], "size": [d_plug, d_plug, h_stem]},
                        attach="in_lip", world=T(0, 0, z_plug_sink)))
        d_disc = snap(max(1.8 * d_plug, 2.5 * sf), 0.002)
        t_disc = snap(max(0.008, 0.45 * d_plug), 0.002)
        bp.add(PartSpec("stopper_head", "finial", "stopper_stem", "stopper",
                        {"type": "cyl", "segments": lv["neck_seg"], "size": [d_disc, d_disc, t_disc]},
                        attach="on_stopper_stem",
                        details=[("taper", {"axis": "z", "factor": 0.75})],
                        world=T(0, 0, z_plug_sink + h_stem)))

    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
