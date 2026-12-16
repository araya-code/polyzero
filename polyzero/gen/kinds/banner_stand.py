"""banner_stand (medieval_fantasy): a tall pole on tripod legs or a stepped block base with diagonal braces,
crossbar with end caps, finial (cone/sphere), and a flat hanging banner (thin box, optional pointed or
notched swallowtail end, optional front crest) suspended by straps below the crossbar; 1.5-4 m tall,
banner 0.4-1.2 m wide.

Tree: base_hub -> {feet/struts, pole -> {rings, finial, crossbar -> {bar_caps, loops -> banner -> {tails, emblem}}}}.
Flush rule: every joint is a real sink (pole and feet/struts into hub, crossbar through pole, caps onto
crossbar ends, straps wrapping crossbar and sinking into banner top, tails stacked or sunk cleanly below banner)
with distinct cross-section widths so no two parts share a face plane.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, fit_budget, snap
from ..parts_medieval_b import ball_res, cuts, distinct, fit, linear_array_part, lowest, palette, rz, unique_colour

KIND = "banner_stand"
FAMILY = "medieval_fantasy"
BUDGETS = ("tiny", "small")
TAGS = ("thin", "tilted", "open_frame", "hierarchy")

BASE = {
    "wood": "#7A5234",
    "metal": "#5B606B",
    "cloth": "#A83232",
    "trim": "#E2B94B",
    "accent": "#2E4A7D",
}
WOODS = ("#7A5234", "#5C3D26", "#8F6340", "#4A3222", "#3A3F4B")
METALS = ("#5B606B", "#8A8F98", "#3A3F4B", "#9B7B46")
CLOTHS = ("#A83232", "#2B548C", "#2D6A3E", "#5B3A82", "#C28A2E", "#EAE2CE")
TRIMS = ("#E2B94B", "#D9A93B", "#EAE2CE", "#A83232")

# seg: pole/crossbar segments; leg_seg: tripod/strut segments; cuts: pole loopcuts; bcuts: banner cuts;
# bevel: 0/1/2; ball: finial sphere (seg, rings); ring_n: pole rings & strap loops
LEVELS = [
    {"seg": 6, "leg_seg": 4, "cuts": 0, "bcuts": 0, "bevel": 0, "ball": (8, 4), "ring_n": 6, "pads": False},
    {"seg": 8, "leg_seg": 4, "cuts": 1, "bcuts": 0, "bevel": 1, "ball": (8, 4), "ring_n": 6, "pads": False},
    {"seg": 8, "leg_seg": 6, "cuts": 2, "bcuts": 1, "bevel": 1, "ball": (10, 5), "ring_n": 8, "pads": True},
    {"seg": 10, "leg_seg": 6, "cuts": 3, "bcuts": 2, "bevel": 1, "ball": (12, 6), "ring_n": 8, "pads": True},
    {"seg": 12, "leg_seg": 8, "cuts": 4, "bcuts": 2, "bevel": 2, "ball": (12, 6), "ring_n": 10, "pads": True},
    {"seg": 14, "leg_seg": 8, "cuts": 5, "bcuts": 3, "bevel": 2, "ball": (14, 7), "ring_n": 12, "pads": True},
    {"seg": 16, "leg_seg": 8, "cuts": 6, "bcuts": 4, "bevel": 2, "ball": (16, 8), "ring_n": 12, "pads": True},
]
START = {"tiny": 1, "small": 4}


def _params(rng, budget, preset):
    p = {}
    p["H"] = snap(draw(rng, preset, 2.5, 1.5, 4.0), 0.05)
    p["W"] = snap(draw(rng, preset, 0.72, 0.4, 1.2), 0.02)
    p["hb_frac"] = draw(rng, preset, 0.56, 0.42, 0.66)
    p["base_style"] = "tripod" if preset == "plain" else str(rng.choice(["tripod", "block"], p=[0.6, 0.4]))
    p["n_legs"] = 3 if preset == "plain" else int(rng.choice([3, 4]))
    p["leg_splay"] = draw(rng, preset, 34.0, 22.0, 48.0)
    p["hub_z"] = draw(rng, preset, 0.14, 0.10, 0.20)
    p["dp_rel"] = draw(rng, preset, 0.026, 0.018, 0.036)
    p["end_style"] = "notched" if preset == "plain" else str(rng.choice(["notched", "pointed", "square"], p=[0.45, 0.3, 0.25]))
    p["finial"] = "cone" if preset == "plain" else str(rng.choice(["cone", "sphere", "spire"]))
    p["n_loops"] = draw_int(rng, preset, 3, 2, 5)
    p["n_rings"] = draw_int(rng, preset, 2, 1, 3)
    p["emblem"] = (preset != "plain") and chance(rng, 0.55)

    c = palette(rng, BASE, preset, 0.08)
    if preset != "plain":
        c["wood"] = palette(rng, {"w": str(rng.choice(WOODS))}, preset, 0.06)["w"]
        c["metal"] = palette(rng, {"m": str(rng.choice(METALS))}, preset, 0.06)["m"]
        c["cloth"] = palette(rng, {"c": str(rng.choice(CLOTHS))}, preset, 0.08)["c"]
        c["trim"] = palette(rng, {"t": str(rng.choice(TRIMS))}, preset, 0.06)["t"]
    if preset == "hard":
        c["trim"] = palette(rng, {"t": BASE["trim"]}, preset, 0.06)["t"]
    used = ["wood", "metal", "cloth", "trim"]
    if c["cloth"] == c["wood"]:
        c["cloth"] = BASE["cloth"]
    if c["trim"] in (c["cloth"], c["wood"], c["metal"]):
        unique_colour(c, "trim", used, BASE["trim"])
    if distinct(c, used) < 3:
        unique_colour(c, "metal", used, BASE["metal"])
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    H, W = p["H"], p["W"]
    diag = float(np.linalg.norm([W + 0.3, max(0.5, 0.45 * W), H]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])

    dp = snap(max(p["dp_rel"] * H, 2.8 * f), 0.002)
    dc = snap(max(0.75 * dp, 2.2 * f), 0.002)
    tb = snap(max(0.008 * H, 2.2 * f), 0.002)
    tb = min(tb, snap(0.017 * diag, 0.002, low=2.2 * f))

    # Base ---------------------------------------------------------------------------------------------------------
    if p["base_style"] == "tripod":
        n_legs = p["n_legs"]
        zh = snap(p["hub_z"] * H, 0.005, low=0.14)
        dl = snap(max(0.82 * dp, 2.5 * f), 0.002)
        r_in = max(0.85 * dl / float(np.sin(np.pi / n_legs)), 0.35 * dp) + 0.008
        dh = snap(max(2.2 * dp, 2.0 * (r_in + 0.72 * dl), 0.09), 0.005)
        hh = snap(max(1.8 * dp, 0.07), 0.005)
        hdet = [("taper", {"axis": "z", "factor": 0.8})]
        w = fit(max(f, 0.15 * hh), hh, f)
        if lv["bevel"] and w:
            hdet.append(("bevel", {"edges": "top_ring", "width": w, "segments": lv["bevel"]}))
        bp.add(PartSpec("hub", "base", None, "metal",
                        {"type": "cyl", "segments": lv["seg"], "size": [dh, dh, hh]},
                        attach="above_tripod", details=hdet, world=T(0, 0, zh)))
        alpha = p["leg_splay"]
        z_join = zh + 0.45 * hh
        leg = {"type": "cyl", "segments": lv["leg_seg"], "size": [dl, dl, 1.0]}
        r_out = r_in + z_join * float(np.tan(np.radians(alpha)))
        zp = 0.0
        for _ in range(4):
            dx, dz = r_in - r_out, z_join - zp
            leg["size"][2] = round(float(np.hypot(dx, dz)), 4)
            lpre = T(r_out, 0, zp) @ R(0, float(np.degrees(np.arctan2(dx, dz))), 0)
            low = lowest(leg, lpre)
            if abs(low) < 1e-4:
                break
            zp -= low
        bp.add(PartSpec("feet", "leg", "hub", "wood", leg, attach="splayed_from_hub", pre=lpre,
                        arrays=[{"mode": "radial", "count": n_legs, "axis": "z", "angle": 360}],
                        world=rz(45.0 if n_legs == 4 else 30.0)))
        if lv["pads"] and budget == "small":
            pad_d = snap(1.5 * dl, 0.002)
            pad_h = snap(max(0.45 * dl, 2.2 * f), 0.002)
            bp.add(PartSpec("foot_pads", "foot", "feet", "metal",
                            {"type": "cyl", "segments": lv["leg_seg"], "size": [pad_d, pad_d, pad_h]},
                            attach="on_leg_tips", pre=T(r_out, 0, 0),
                            arrays=[{"mode": "radial", "count": n_legs, "axis": "z", "angle": 360}],
                            world=rz(45.0 if n_legs == 4 else 30.0)))
        z_pole_start = zh + 0.35 * hh
    else:
        wb = snap(max(0.42 * W, 0.34), 0.01)
        db = snap(max(0.75 * wb, 0.24), 0.01)
        hb = snap(max(0.05 * H, 0.07), 0.005)
        bdet = []
        w = fit(max(f, 0.15 * hb), hb, f)
        if lv["bevel"] and w:
            bdet.append(("bevel", {"edges": "top_ring", "width": w, "segments": lv["bevel"]}))
        bp.add(PartSpec("base_plinth", "base", None, "wood",
                        {"type": "box", "size": [wb, db, hb]},
                        attach="ground", details=bdet, world=np.eye(4)))
        dc_col = snap(max(2.4 * dp, 0.09), 0.005)
        hc_col = snap(max(1.5 * hb, 0.08), 0.005)
        cdet = [("taper", {"axis": "z", "factor": 0.72})]
        bp.add(PartSpec("hub", "collar", "base_plinth", "metal",
                        {"type": "cyl", "segments": lv["seg"], "size": [dc_col, dc_col, hc_col]},
                        attach="stacked_on_plinth", details=cdet, world=T(0, 0, hb)))
        z_pole_start = hb + 0.4 * hc_col
        # Two mirrored diagonal buttress struts from base_plinth top sides up to the pole
        ds = snap(min(0.55 * dp, max(0.48 * dp, 2.2 * f)), 0.002)
        dp = max(dp, snap(2.6 * ds, 0.002))
        z_top_strut = hb + max(0.14 * H, 2.2 * hc_col)
        r_base = 0.40 * wb
        r_pole = max(0.55 * ds + 0.005, 0.30 * dp)
        dx, dz = r_pole - r_base, z_top_strut - (hb - 0.008)
        L_strut = round(float(np.hypot(dx, dz)), 4)
        s_ang = float(np.degrees(np.arctan2(dx, dz)))
        bp.add(PartSpec("struts", "brace", "base_plinth", "wood",
                        {"type": "cyl", "segments": lv["leg_seg"], "size": [ds, ds, L_strut]},
                        attach="base_to_pole",
                        pre=T(r_base, 0, hb - 0.008) @ R(0, s_ang, 0),
                        mirror_ops=["x"], world=np.eye(4)))

    # Pole & Finial ------------------------------------------------------------------------------------------------
    hf = snap(max(0.06 * H, 2.5 * dp), 0.005)
    z_pole_top = snap(H - 0.75 * hf, 0.005)
    pole_len = round(z_pole_top - z_pole_start, 4)
    bp.add(PartSpec("pole", "pole", "hub", "wood",
                    {"type": "cyl", "segments": lv["seg"], "size": [dp, dp, pole_len]},
                    attach="sunk_in_hub", details=cuts("z", lv["cuts"], 0.15, 0.85),
                    world=T(0, 0, z_pole_start)))

    # Finial on pole top
    df = snap(max(2.0 * dp, 3.0 * f), 0.002)
    if p["finial"] == "sphere":
        fs, fr = ball_res(df, lv["ball"][0], lv["ball"][1], f)
        fprim = {"type": "uvsphere", "segments": fs, "rings": fr, "size": [df, df, round(1.1 * df, 4)]}
        fdet = []
        zf = z_pole_top - 0.25 * df
    elif p["finial"] == "spire":
        fprim = {"type": "cone", "segments": max(6, lv["seg"]), "size": [df, df, round(1.5 * hf, 4)]}
        fdet = []
        zf = z_pole_top - 0.2 * hf
    else:
        fprim = {"type": "cone", "segments": max(6, lv["seg"]), "size": [df, df, hf]}
        fdet = []
        zf = z_pole_top - 0.2 * hf
    bp.add(PartSpec("finial", "finial", "pole", "trim", fprim, attach="on_pole_top",
                    details=fdet, world=T(0, 0, zf)))

    # Crossbar -----------------------------------------------------------------------------------------------------
    z_bar = snap(z_pole_top - max(0.06 * H, 1.5 * dc), 0.005)
    W_bar = snap(W + max(0.14 * W, 0.08), 0.01)
    y_bar = -round(0.55 * dp + 0.5 * dc + 0.004, 4)
    # Bracket collar connecting pole to forward-offset crossbar (ends at crossbar centre y_bar, clear of loop faces)
    b_y_back = 0.4 * dp
    b_y_front = y_bar
    b_len = round(b_y_back - b_y_front, 4)
    bp.add(PartSpec("bracket", "bracket", "pole", "metal",
                    {"type": "box", "size": [round(1.35 * dp, 4), b_len, round(1.35 * dc, 4)]},
                    attach="clamp_on_pole",
                    world=T(0, round(0.5 * (b_y_back + b_y_front), 4), round(z_bar - 0.675 * dc, 4))))
    bp.add(PartSpec("crossbar", "crossbar", "bracket", "wood",
                    {"type": "cyl", "segments": lv["seg"], "size": [dc, dc, W_bar]},
                    attach="in_bracket",
                    details=cuts("z", min(lv["cuts"], 3), 0.15, 0.85),
                    world=T(-W_bar / 2, y_bar, z_bar) @ R(0, 90, 0)))

    # Crossbar end caps (small colour accent)
    cap_d = snap(max(1.45 * dc, 3.0 * f), 0.002)
    cap_l = snap(max(1.3 * cap_d, 3.0 * f), 0.002)
    bp.add(PartSpec("bar_caps", "cap", "crossbar", "trim",
                    {"type": "cone", "segments": max(6, lv["seg"]), "size": [cap_d, cap_d, cap_l]},
                    attach="on_bar_ends",
                    pre=T(W_bar / 2 - 0.2 * cap_l, y_bar, z_bar) @ R(0, 90, 0),
                    mirror_ops=["x"], world=np.eye(4)))

    # Hanging loops/straps (creates open gap between crossbar and banner) -----------------------------------------
    gap_h = snap(max(0.032 * H, 0.045, 3.0 * f), 0.005)
    loop_w = snap(max(1.8 * tb, 0.025, 2.5 * f), 0.002)
    loop_t = snap(max(1.4 * tb, 2.2 * f), 0.002)
    loop_h = round(gap_h + 0.52 * dc + 0.015, 4)
    nl = p["n_loops"]
    x0_l = -0.38 * W
    dx_l = (0.76 * W) / max(nl - 1, 1)
    z_banner_top = z_bar - 0.5 * dc - gap_h
    bp.add(linear_array_part(
        "loops", "strap", "crossbar", "metal",
        {"type": "box", "size": [loop_w, loop_t, loop_h]},
        attach="hang_from_bar",
        pre=T(x0_l, y_bar, z_banner_top - 0.012),
        count=nl, offset=[dx_l, 0.0, 0.0],
    ))

    # Pole rings (decorative bands along lower pole) ----------------------------------------------------------------
    nr = p["n_rings"]
    dr = snap(1.65 * dp, 0.002)
    hr = snap(max(0.7 * dp, 2.5 * f), 0.002)
    zr0 = z_pole_start + 0.18 * pole_len
    zr1 = z_pole_start + 0.52 * pole_len
    bp.add(linear_array_part(
        "pole_rings", "ring", "pole", "metal",
        {"type": "cyl", "segments": lv["ring_n"], "size": [dr, dr, hr]},
        attach="around_pole",
        pre=T(0, 0, zr0),
        count=nr, offset=[0.0, 0.0, (zr1 - zr0) / max(nr - 1, 1)],
    ))

    # Banner cloth -------------------------------------------------------------------------------------------------
    z_floor_clear = (p["hub_z"] * H + 0.08) if p["base_style"] == "tripod" else (hb + 0.08)
    max_hb = max(0.35, z_banner_top - z_floor_clear)
    hb_cloth = snap(min(p["hb_frac"] * H, max_hb), 0.01)
    tail_h = snap(min(0.28 * W, 0.28 * hb_cloth), 0.005) if p["end_style"] != "square" else 0.0
    body_h = round(hb_cloth - tail_h, 4)
    z_body_bot = z_banner_top - body_h
    bdet = []
    if lv["bcuts"] > 0:
        bdet += cuts("z", lv["bcuts"], 0.15, 0.85)
    bw = fit(max(f, 0.25 * tb), tb, f)
    if lv["bevel"] and bw:
        bdet.append(("bevel", {"edges": "all", "width": bw, "segments": 1}))
    bp.add(PartSpec("banner", "banner", "loops", "cloth",
                    {"type": "box", "size": [W, tb, body_h]},
                    attach="hung_on_loops", details=bdet,
                    world=T(0, y_bar, z_body_bot)))

    if p["end_style"] == "pointed":
        # 4-sided pyramid tip pointing down, stacked on banner bottom (opposite normals)
        bp.add(PartSpec("banner_tail", "tail", "banner", "cloth",
                        {"type": "cone", "segments": 4, "size": [W, tb, round(tail_h, 4)]},
                        attach="on_banner_bottom",
                        world=T(0, y_bar, z_body_bot) @ R(180, 0, 0)))
    elif p["end_style"] == "notched":
        # Mirrored swallowtail wedges stacked cleanly at banner bottom, leaving a central V-notch
        gap_c = snap(max(0.03 * W, 2.2 * f), 0.002)
        tw = round((W - gap_c) / 2.0, 4)
        bp.add(PartSpec("banner_tails", "tail", "banner", "cloth",
                        {"type": "wedge", "size": [tb, tw, round(tail_h, 4)]},
                        attach="on_banner_bottom",
                        pre=T(gap_c / 2.0 + tw / 2.0, y_bar, z_body_bot) @ R(180, 0, 90),
                        mirror_ops=["x"], world=np.eye(4)))

    max_parts = 12 if budget == "tiny" else 24
    if p["emblem"] and len(bp.parts) < max_parts:
        ew = snap(min(0.32 * W, 0.30 * body_h), 0.005, low=4 * f)
        et = snap(max(0.7 * tb, 2.2 * f), 0.002)
        bp.add(PartSpec("emblem", "emblem", "banner", "accent",
                        {"type": "cyl", "segments": 4 if lv["seg"] < 10 else 6, "size": [ew, ew, et]},
                        attach="front_of_banner",
                        world=T(0, y_bar - 0.5 * tb + 0.35 * et, z_body_bot + 0.55 * body_h) @ R(90, 0, 0)))

    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
