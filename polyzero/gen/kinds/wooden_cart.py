"""wooden_cart (medieval_fantasy): a plank bed 1.2-3 m long on 2 or 4 spoked wheels, with side boards (solid
planks, or two rails on inner stakes), end boards (the tail one optional), axles under the bed, pull shafts
sloping from under the bed's front to the ground (a pair with a crossbar; or one pole with a yoke bar on
four-wheel wagons) and an optional load (a row of crates or sacks).

Wheels: hub (cyl along y round the axle) -> spokes (6-12 boxes, a radial array about the wheel axis) -> rim (a
square-section torus). One wheel per side is modelled and the hub carries part mirror y, so every wheel is its own
built part (a planar spoke disc: thin). Four-wheel wagons add a linear array along x to the hub, spokes and rim.
Tree: bed -> axle -> hub -> spokes -> rim; hub -> hub_cap; bed -> side_boards -> stakes; bed -> end_boards;
bed -> shafts -> crossbar; bed -> load.
Contact: the axle's top flat is stacked on the bed's bottom; spoke ends are buried in the hub and in the rim tube
(radii solved against the polygon's inner vertices); the shafts' rear top edge is 5 mm inside the bed bottom and
their front bottom edge on the ground; boards stack on the bed top; stakes and end boards sink 5-10 mm.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, fit_budget, snap
from ..parts_medieval_a import cuts, distinct, fit, lowest, palette, torus_thickness

KIND = "wooden_cart"
FAMILY = "medieval_fantasy"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "thin", "open_frame", "hierarchy")

BASE = {"bed": "#8B5E3C", "board": "#A9714B", "wheel": "#6E4A2F", "iron": "#3A3F4B", "axle": "#5C3D26",
        "load": "#D8C9A3", "crate": "#C49A6C", "cap": "#B08D57"}
WOODS = ("#8B5E3C", "#A9714B", "#6E4A2F", "#9C6B43")
LOADS = ("#D8C9A3", "#C9B27C", "#8E9A5B")

# rim/hub segments; spoke cuts; bed cuts; board bevel; load segments; axle segments
LEVELS = [
    {"rim": 8, "hub": 8, "scuts": 0, "bcuts": 0, "bevel": 0, "load": (8, 4), "axle": 8},
    {"rim": 12, "hub": 8, "scuts": 0, "bcuts": 1, "bevel": 1, "load": (8, 4), "axle": 8},
    {"rim": 12, "hub": 12, "scuts": 1, "bcuts": 2, "bevel": 1, "load": (8, 6), "axle": 8},
    {"rim": 16, "hub": 12, "scuts": 1, "bcuts": 3, "bevel": 1, "load": (12, 6), "axle": 12},
    {"rim": 16, "hub": 16, "scuts": 2, "bcuts": 4, "bevel": 2, "load": (12, 6), "axle": 12},
    {"rim": 16, "hub": 16, "scuts": 3, "bcuts": 6, "bevel": 2, "load": (16, 8), "axle": 16},
    {"rim": 16, "hub": 16, "scuts": 5, "bcuts": 8, "bevel": 2, "load": (16, 8), "axle": 16},
    {"rim": 16, "hub": 16, "scuts": 8, "bcuts": 12, "bevel": 2, "load": (16, 8), "axle": 16},
]
START = {"small": 1, "medium": 4}


def _params(rng, budget, preset):
    p = {}
    p["L"] = snap(draw(rng, preset, 2.0, 1.2, 3.0), 0.05)
    p["Wb"] = snap(float(np.clip(p["L"] * draw(rng, preset, 0.55, 0.45, 0.7), 0.8, 1.6)), 0.05)
    p["tb"] = snap(draw(rng, preset, 0.08, 0.06, 0.1), 0.005)
    if preset == "plain":
        p["wheels"] = 2
    else:
        p["wheels"] = 4 if (p["L"] >= 1.8 and chance(rng, 0.45)) else 2
    if p["wheels"] == 2:
        p["Dw"] = snap(min(draw(rng, preset, 1.0, 0.75, 1.3), 0.6 * p["L"] + 0.2), 0.02)
    else:
        p["Dw"] = snap(min(draw(rng, preset, 0.75, 0.6, 0.9), 0.5 * p["L"]), 0.02)
    p["spokes"] = 8 if preset == "plain" else int(rng.choice([6, 8, 10, 12]))
    p["hs"] = draw(rng, preset, 0.3, 0.2, 0.45)
    p["sides"] = "solid" if preset == "plain" else str(rng.choice(["solid", "rails"]))
    p["tail"] = True if preset == "plain" else chance(rng, 0.6)
    p["pole"] = p["wheels"] == 4 and chance(rng, 0.6)
    p["reach"] = draw(rng, preset, 1.0, 0.7, 1.4)          # shaft reach beyond the bed front / Dw-ish (m)
    p["load"] = "none" if preset == "plain" else str(rng.choice(["none", "crates", "sacks"], p=[0.4, 0.3, 0.3]))
    p["caps"] = preset == "hard" or (preset == "varied" and chance(rng, 0.5))
    p["stakes"] = draw_int(rng, preset, 4, 3, 6)
    c = palette(rng, BASE, preset, 0.1)
    if preset != "plain":
        c["bed"] = palette(rng, {"w": str(rng.choice(WOODS))}, preset, 0.06)["w"]
        c["board"] = c["bed"] if chance(rng, 0.4) else c["board"]
        c["load"] = palette(rng, {"l": str(rng.choice(LOADS))}, preset, 0.06)["l"]
    c["axle"] = c["wheel"] if preset != "hard" else c["axle"]
    if preset == "hard":
        c["cap"] = palette(rng, {"c": BASE["cap"]}, preset, 0.05)["c"]   # hub caps: a small colour
    p["colours"] = c
    return p


def _shaft_fit(H0, x0, w, x_front):
    """Shaft tilt (deg) and length so the rear top edge is at (x0, H0) and the front bottom edge on the ground at
    about x_front; tilt kept in 12-50 deg."""
    best = None
    for th in np.arange(12.0, 50.01, 0.25):
        t = np.radians(th)
        Ls = (H0 - w * np.cos(t)) / np.sin(t)
        xf = x0 + Ls * np.cos(t) - w * np.sin(t)
        err = abs(xf - x_front)
        if Ls > 0 and (best is None or err < best[0]):
            best = (err, float(th), float(Ls))
    return best[1], best[2]


def _blueprint(p, budget, lv):
    L, Wb, tb, Dw = p["L"], p["Wb"], p["tb"], p["Dw"]
    four = p["wheels"] == 4
    reach = p["reach"]
    f = feature_floor(float(np.linalg.norm([L + reach + 0.6, Wb + 0.6, Dw + p["hs"]])))
    bp = Blueprint(KIND, budget, p["colours"])
    Rw = Dw / 2
    da = snap(max(0.07 * Dw, 0.05), 0.005)
    zb = Rw + da / 2
    bdet = cuts("x", lv["bcuts"], 0.05, 0.95)
    w = fit(max(f, 0.2 * tb), tb, f)
    if lv["bevel"] and w:
        bdet = [("bevel", {"edges": "all", "width": w, "segments": 1})] + bdet
    bp.add(PartSpec("bed", "bed", None, "bed", {"type": "box", "size": [L, Wb, tb]}, attach="on_axle",
                    details=bdet, world=T(0, 0, zb)))
    top = zb + tb

    # side + end boards -------------------------------------------------------------------------------------------
    g = 0.02
    ts = snap(max(0.045, 3 * f), 0.005)
    hs = snap(p["hs"], 0.01)
    ys = Wb / 2 - g - ts / 2
    sdet = []
    w = fit(max(f, 0.15 * ts), ts, f)
    if lv["bevel"] and w:
        sdet.append(("bevel", {"edges": "top_ring", "width": w, "segments": lv["bevel"]}))
    sdet += cuts("x", max(lv["bcuts"] // 2, 0), 0.05, 0.95)
    lb = L - 2 * g
    if p["sides"] == "solid":
        bp.add(PartSpec("side_boards", "side_board", "bed", "board", {"type": "box", "size": [lb, ts, hs]},
                        attach="stacked_on_bed", pre=T(0, ys, top), details=sdet, mirror_ops=["y"],
                        world=np.eye(4)))
        end_h = snap(0.85 * hs, 0.01)
    else:
        hb_ = snap(0.36 * hs, 0.01)
        gap = hs - 2 * hb_
        bp.add(PartSpec("side_boards", "side_board", "bed", "board", {"type": "box", "size": [lb, ts, hb_]},
                        attach="stacked_on_bed", pre=T(0, ys, top), details=sdet,
                        arrays=[{"mode": "linear", "count": 2, "offset": [0.0, 0.0, round(hb_ + gap, 4)]}],
                        mirror_ops=["y"], world=np.eye(4)))
        st = snap(max(0.05, 3 * f), 0.005)
        ns = p["stakes"]
        span = lb - 0.4 - 2 * st
        yst = ys - ts / 2 - st / 2 + 0.005
        bp.add(PartSpec("stakes", "stake", "side_boards", "wheel", {"type": "box", "size": [st, st, round(hs + 0.05, 4)]},
                        attach="sunk_in_bed", pre=T(-span / 2, yst, top - 0.01),
                        arrays=[{"mode": "linear", "count": ns, "offset": [round(span / (ns - 1), 4), 0.0, 0.0]}],
                        mirror_ops=["y"], world=np.eye(4)))
        end_h = snap(hs - 0.5 * hb_, 0.01)
    te = snap(max(0.04, 3 * f), 0.005)
    le = round(Wb - 2 * g - 2 * ts + 0.01, 4)
    xe = L / 2 - g - te / 2 - 0.01
    eprim = {"type": "box", "size": [te, le, round(end_h + 0.01, 4)]}     # sunk 10 mm: bottoms not flush
    if p["tail"]:
        bp.add(PartSpec("end_boards", "end_board", "bed", "board", eprim, attach="stacked_between_sides",
                        pre=T(xe, 0, top - 0.01), details=list(sdet[:1]), mirror_ops=["x"], world=np.eye(4)))
    else:
        bp.add(PartSpec("end_boards", "end_board", "bed", "board", eprim, attach="stacked_between_sides",
                        details=list(sdet[:1]), world=T(xe, 0, top - 0.01)))

    # axle + wheels ---------------------------------------------------------------------------------------------
    hr = snap(max(0.07 * Dw, 0.05), 0.005)                # rim depth along y
    rw = snap(max(0.075 * Dw, 0.0758 * Rw + 0.02 if lv["rim"] == 8 else 0.05), 0.005)
    lh = snap(max(1.6 * hr, 0.12), 0.005)                # hub length
    yw = Wb / 2 + 0.03 + max(hr, lh) / 2
    k = p["spokes"]
    ws = snap(max(0.045 * Dw, 0.03, 2.5 * f), 0.002)
    tsp = snap(min(0.6 * hr, lh - 0.02), 0.002)
    r0 = 1.18 * (ws / 2) / np.sin(np.pi / k)
    dh = snap(max(0.2 * Dw, 2 * (np.hypot(r0, ws / 2) + 0.015)) / np.cos(np.pi / lv["hub"]) * 1.0, 0.005)
    r_hub = dh / 2                                       # flat radius (segments % 4 == 0)
    r0 = min(r0, r_hub - 0.02) if r0 < r_hub - 0.02 else r0
    inner_v = (Rw - rw) / np.cos(np.pi / lv["rim"])      # rim inner surface at its vertices
    outer_f = Rw - 0.006 - (ws / 2) ** 2 / (2 * Rw)
    r1 = 0.5 * (inner_v + 0.006 + outer_f)
    if four:
        dx = snap(0.62 * L, 0.01)
        x_ax = -dx / 2
    else:
        dx = 0.0
        x_ax = snap(-0.06 * L, 0.01)
    za = Rw
    La = round(2 * (yw + lh / 2 + 0.035), 4)
    aprim = {"type": "cyl", "segments": lv["axle"], "size": [da, da, La]}
    wheel_arr = [{"mode": "linear", "count": 2, "offset": [dx, 0.0, 0.0]}] if four else []
    if four:
        bp.add(PartSpec("axle", "axle", "bed", "axle", aprim, attach="stacked_under_bed",
                        pre=T(x_ax, -La / 2, za) @ R(-90, 0, 0), arrays=list(wheel_arr), world=np.eye(4)))
    else:
        bp.add(PartSpec("axle", "axle", "bed", "axle", aprim, attach="stacked_under_bed",
                        world=T(x_ax, -La / 2, za) @ R(-90, 0, 0)))
    hprim = {"type": "cyl", "segments": lv["hub"], "size": [dh, dh, lh]}
    hdet = []
    w = fit(max(f, 0.08 * dh), lh, f)
    if lv["bevel"] and w:
        hdet.append(("bevel", {"edges": "top_ring", "width": w, "segments": 1}))
    bp.add(PartSpec("hub", "wheel_hub", "axle", "wheel", hprim, attach="round_axle", details=hdet,
                    arrays=list(wheel_arr), world=T(x_ax, yw - lh / 2, za) @ R(-90, 0, 0), part_mirror="y"))
    sprim = {"type": "box", "size": [ws, tsp, round(r1 - r0, 4)]}
    sp_arr = [{"mode": "radial", "count": k, "axis": "y", "angle": 360}] + list(wheel_arr)
    bp.add(PartSpec("spokes", "spoke", "hub", "wheel", sprim, attach="hub_to_rim", pre=T(0, -tsp / 2 + tsp / 2, r0),
                    details=cuts("z", lv["scuts"], 0.15, 0.85), arrays=sp_arr, world=T(x_ax, yw, za)))
    rprim = {"type": "torus", "segments": lv["rim"], "minor_segments": 4,
             "thickness": torus_thickness((Rw - rw) / Rw), "size": [round(2 * Rw, 4), round(2 * Rw, 4), hr]}
    bp.add(PartSpec("rim", "wheel_rim", "spokes", "iron", rprim, attach="on_spoke_ends", arrays=list(wheel_arr),
                    world=T(x_ax, yw + hr / 2, za) @ R(90, 0, 0)))
    if p["caps"]:
        dc = snap(max(1.6 * da, 0.5 * dh), 0.005)
        hc = snap(max(0.03, 3 * f), 0.005)
        if abs(0.7 * hc - 0.035) < 0.006:              # cap face must not share the axle end's plane
            hc = snap(hc + 0.015, 0.005)
        bp.add(PartSpec("hub_cap", "hub_cap", "hub", "cap", {"type": "cyl", "segments": lv["axle"], "size": [dc, dc, hc]},
                        attach="on_hub_end", arrays=list(wheel_arr),
                        world=T(x_ax, yw + lh / 2 - 0.3 * hc, za) @ R(-90, 0, 0)))

    # shafts ------------------------------------------------------------------------------------------------------
    pen = 0.005
    H0 = zb + pen
    sw = snap(max(0.06 + 0.02 * (L - 1.2), 3 * f), 0.005)
    front_axle = x_ax + dx
    x0 = snap(max(front_axle + da / 2 + 0.06, L / 2 - 0.45 * L), 0.01)
    th, Ls = _shaft_fit(H0, x0, sw, L / 2 + reach)
    sprim = {"type": "box", "size": [round(Ls, 4), sw, sw]}
    if p["pole"]:
        pre = T(x0, 0, H0) @ R(0, th, 0) @ T(Ls / 2, 0, -sw)
        pre = T(0, 0, -lowest(sprim, pre)) @ pre
        bp.add(PartSpec("shafts", "pole", "bed", "bed", sprim, attach="under_bed_front", world=pre))
        bar_len = snap(0.55 * Wb, 0.01)
    else:
        ysh = snap(min(Wb / 2 - 0.12, 0.32), 0.01)
        pre = T(x0, ysh, H0) @ R(0, th, 0) @ T(Ls / 2, 0, -sw)
        pre = T(0, 0, -lowest(sprim, pre)) @ pre
        bp.add(PartSpec("shafts", "shaft", "bed", "bed", sprim, attach="under_bed_front", pre=pre,
                        mirror_ops=["y"], world=np.eye(4)))
        bar_len = round(2 * ysh + 0.6 * sw, 4)
    t = np.radians(th)
    d = np.array([np.cos(t), 0.0, -np.sin(t)])
    nrm = np.array([np.sin(t), 0.0, np.cos(t)])
    cw = snap(0.7 * sw, 0.005)
    ch = snap(0.75 * sw, 0.005)
    s = Ls - 0.12 - cw
    P = np.array([x0, 0.0, H0 - lowest(sprim, T(x0, 0, H0) @ R(0, th, 0) @ T(Ls / 2, 0, -sw))]) + s * d - 0.5 * sw * nrm
    zc = max(float(P[2]) - ch / 2, 0.01)
    bp.add(PartSpec("crossbar", "crossbar", "shafts", "bed", {"type": "box", "size": [cw, bar_len, ch]},
                    attach="through_shafts", world=T(float(P[0]), 0, zc)))

    # load ----------------------------------------------------------------------------------------------------------
    xin = L / 2 - g - te - 0.04
    yin = Wb / 2 - g - ts - (0.06 if p["sides"] == "rails" else 0.0) - 0.03
    if p["load"] == "crates":
        cs = snap(min(0.5, 1.4 * yin, 0.9 * hs + 0.15), 0.01)
        m = int(np.clip(np.floor((2 * xin + 0.06) / (cs + 0.06)), 1, 3))
        pitch = cs + 0.06
        cdet = []
        w = fit(max(f, 0.06 * cs), cs, f)
        if lv["bevel"] and w:
            cdet.append(("bevel", {"edges": "all", "width": w, "segments": 1}))
        cprim = {"type": "box", "size": [cs, cs, cs]}
        if m > 1:
            bp.add(PartSpec("load", "crate", "bed", "crate", cprim, attach="stacked_on_bed",
                            pre=T(-(m - 1) * pitch / 2, 0, top), details=cdet,
                            arrays=[{"mode": "linear", "count": m, "offset": [round(pitch, 4), 0.0, 0.0]}],
                            world=np.eye(4)))
        else:
            bp.add(PartSpec("load", "crate", "bed", "crate", cprim, attach="stacked_on_bed", details=cdet,
                            world=T(0, 0, top)))
    elif p["load"] == "sacks":
        sx = snap(min(0.6, 0.8 * xin), 0.01)
        sy = snap(min(0.45, 1.5 * yin), 0.01)
        sz = snap(0.6 * sy, 0.01)
        m = int(np.clip(np.floor((2 * xin) / (sx + 0.04)), 1, 3))
        pitch = sx + 0.04
        s_, r_ = lv["load"]
        sprim2 = {"type": "uvsphere", "segments": s_, "rings": r_, "size": [sx, sy, sz]}
        z = top - 0.12 * sz
        if m > 1:
            bp.add(PartSpec("load", "sack", "bed", "load", sprim2, attach="sunk_on_bed",
                            pre=T(-(m - 1) * pitch / 2, 0, z),
                            arrays=[{"mode": "linear", "count": m, "offset": [round(pitch, 4), 0.0, 0.0]}],
                            world=np.eye(4)))
        else:
            bp.add(PartSpec("load", "sack", "bed", "load", sprim2, attach="sunk_on_bed", world=T(0, 0, z)))
    return bp


def _fix_colours(p):
    c = p["colours"]
    used = ["bed", "board", "wheel", "iron", "axle"] + (["cap"] if p["caps"] else []) \
        + (["crate"] if p["load"] == "crates" else ["load"] if p["load"] == "sacks" else [])
    for merge, into in (("board", "bed"), ("axle", "wheel"), ("crate", "board")):
        if distinct(c, used) <= 6:
            break
        c[merge] = c[into]
    if distinct(c, used) < 3:
        c["board"] = BASE["board"] if c["bed"] != BASE["board"] else BASE["bed"]
    return p


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _fix_colours(_params(rng, budget, preset))
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
