"""weapon_rack (medieval_fantasy): a wooden frame 1-2.5 m wide (two cross feet, two uprights on them, a top rail
through the uprights, a butt rail across the feet in front, optional mid rail and upright caps) holding a row of
3-8 weapons leaning back 12-30 deg: their butts sunk in the butt rail, their backs resting on the top rail's front
edge. One or two groups (spears: shaft + socket + leaf head; swords hilt up: blade + guard + grip + pommel; axes:
haft + eye + flared blade), each group a linear array. Optional round shield hung flat on the end upright.

Tree: feet -> uprights -> top_rail -> {spear: shafts -> sockets -> heads | sword: blades -> guards -> grips ->
pommels | axe: hafts -> eyes -> axe_blades}; uprights -> mid_rail, caps, shield -> boss, shield_rim;
feet -> butt_rail.
Lean: each group lives in a frame T(0, y0, z0) R(-a, 0, 0) (its butts' centre line); y0 is solved so the weapon's
back crosses the top rail's front face 5 mm deep at the rail's top edge (contact by construction, no gap below).
Flush rule: box sections differ where boxes meet (feet wider than uprights, rails thinner, guard thicker than the
blade); rail ends stop inside the uprights; the shield's back face is a stacked contact on the upright.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, fit_budget, snap
from ..parts_medieval_a import cuts, fit, palette, torus_thickness

KIND = "weapon_rack"
FAMILY = "medieval_fantasy"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "thin", "open_frame", "hierarchy")

BASE = {"frame": "#8B5E3C", "rail": "#6E4A2F", "shaft": "#C49A6C", "metal": "#A7ADB5", "grip": "#4A2E1F",
        "paint": "#2F5D9B", "gold": "#D9A93B"}
PAINTS = ("#B23A3A", "#2F5D9B", "#2E6B3A", "#E3B23C", "#EDE6D6")
WOODS = ("#8B5E3C", "#6E4A2F", "#A9714B", "#5C3D26")

# seg: shafts/grips; cuts: loopcuts on shafts; bevel: frame bevel segments; rcuts: rail loopcuts; sh: shield seg
LEVELS = [
    {"seg": 6, "cuts": 0, "bevel": 0, "rcuts": 0, "sh": 8, "ball": (8, 4), "rim": False},
    {"seg": 6, "cuts": 0, "bevel": 1, "rcuts": 0, "sh": 8, "ball": (8, 4), "rim": False},
    {"seg": 8, "cuts": 1, "bevel": 1, "rcuts": 1, "sh": 12, "ball": (8, 4), "rim": True},
    {"seg": 8, "cuts": 2, "bevel": 1, "rcuts": 2, "sh": 12, "ball": (8, 6), "rim": True},
    {"seg": 12, "cuts": 2, "bevel": 2, "rcuts": 3, "sh": 16, "ball": (12, 6), "rim": True},
    {"seg": 12, "cuts": 4, "bevel": 2, "rcuts": 4, "sh": 16, "ball": (12, 6), "rim": True},
    {"seg": 16, "cuts": 5, "bevel": 2, "rcuts": 6, "sh": 16, "ball": (16, 8), "rim": True},
    {"seg": 16, "cuts": 8, "bevel": 2, "rcuts": 8, "sh": 16, "ball": (16, 8), "rim": True},
]
START = {"small": 1, "medium": 4}
TYPES = ("spear", "sword", "axe")


def _params(rng, budget, preset):
    p = {}
    p["W"] = snap(draw(rng, preset, 1.6, 1.0, 2.5), 0.05)
    p["u"] = snap(draw(rng, preset, 0.08, 0.06, 0.11), 0.005)
    p["alpha"] = draw(rng, preset, 18.0, 12.0, 30.0)
    if preset == "plain":
        types = [str(rng.choice(["spear", "sword"]))]
    else:
        types = [str(rng.choice(TYPES))]
        if chance(rng, 0.45):
            types.append(str(rng.choice([t for t in TYPES if t != types[0]])))
    p["types"] = types
    inner = p["W"] - p["u"] - 0.04
    cap = int(np.clip(np.floor(inner / 0.15), 3, 8))
    n = draw_int(rng, preset, min(5, cap), 3, cap)
    if len(types) == 2:
        n = max(n, 4)
        n1 = n // 2 if preset == "plain" else int(rng.integers(2, n - 1))
        p["counts"] = [n1, n - n1]
    else:
        p["counts"] = [n]
    p["ds"] = draw(rng, preset, 0.036, 0.028, 0.045)
    p["spear_L"] = draw(rng, preset, 2.0, 1.6, 2.4)
    p["sword_L"] = draw(rng, preset, 0.8, 0.65, 1.0)
    p["axe_L"] = draw(rng, preset, 1.0, 0.8, 1.25)
    p["rail_h"] = draw(rng, preset, 0.08, 0.06, 0.11)
    p["mid_rail"] = False if preset == "plain" else chance(rng, 0.5)
    p["caps"] = True if preset == "plain" else chance(rng, 0.6)
    p["cap_style"] = "pyramid" if preset == "plain" else str(rng.choice(["pyramid", "ball"]))
    p["shield"] = False if preset == "plain" else chance(rng, 0.5 if preset == "varied" else 0.6)
    p["upright_extra"] = draw(rng, preset, 0.12, 0.06, 0.25)
    p["feet_h"] = draw(rng, preset, 0.08, 0.06, 0.1)
    c = palette(rng, BASE, preset, 0.1)
    if preset != "plain":
        c["frame"] = palette(rng, {"w": str(rng.choice(WOODS))}, preset, 0.06)["w"]
        c["rail"] = c["frame"] if chance(rng, 0.5) else c["rail"]
        c["paint"] = palette(rng, {"p": str(rng.choice(PAINTS))}, preset, 0.06)["p"]
    if c["rail"] == c["frame"] and c["shaft"] == c["frame"]:
        c["shaft"] = BASE["shaft"]
    p["accent"] = preset == "hard" and chance(rng, 0.8)     # caps / pommels / boss in gold: a small colour
    p["colours"] = c
    return p


def _lean_y(y_face, z_edge, z0, alpha, half, pen=0.005):
    """y of the butts' centre line so a weapon of half-thickness `half` (local y), leaning back `alpha` from z0,
    crosses the face at y_face `pen` deep at height z_edge."""
    ta = np.tan(np.radians(alpha))
    return y_face + pen - half / np.cos(np.radians(alpha)) - (z_edge - z0) * ta


def _group(bp, p, lv, f, kind, idx, xs, pitch, lean, colours_used):
    """One weapon group: parts in the lean frame `lean`, first copy at x = xs, `count` copies `pitch` apart."""
    n = p["counts"][idx]
    arr = [{"mode": "linear", "count": n, "offset": [round(pitch, 4), 0.0, 0.0]}]
    sfx = "" if idx == 0 else "_2"
    seg = lv["seg"]
    ds = p["ds"]
    if kind == "spear":
        L = p["spear_L"]
        bp.add(PartSpec("shafts" + sfx, "shaft", "top_rail", "shaft", {"type": "cyl", "segments": seg, "size": [ds, ds, L]},
                        attach="lean_on_rail", pre=T(xs, 0, 0), details=cuts("z", lv["cuts"], 0.1, 0.9),
                        arrays=arr, world=lean))
        hs = snap(1.35 * ds, 0.002)
        hh = snap(max(2.0 * ds, 0.06), 0.005)
        bp.add(PartSpec("sockets" + sfx, "socket", "shafts" + sfx, "metal",
                        {"type": "cyl", "segments": seg, "size": [hs, hs, hh]}, attach="sunk_on_top",
                        pre=T(xs, 0, L - 0.4 * hh), arrays=arr, world=lean))
        hw = snap(min(max(2.2 * ds, 0.06), 0.8 * pitch), 0.005)
        ht = snap(max(0.5 * hw, 0.7 * hs + 0.006, 2.5 * f), 0.002)
        hl = snap(4.5 * hw, 0.01)
        bp.add(PartSpec("heads" + sfx, "spear_head", "sockets" + sfx, "metal",
                        {"type": "cone", "segments": 4, "size": [hw, ht, hl]}, attach="sunk_on_top",
                        pre=T(xs, 0, L + 0.6 * hh - 0.3 * hh), arrays=arr, world=lean))
        colours_used += ["shaft", "metal"]
        return L + 0.9 * hh + hl, ds / 2
    if kind == "sword":
        Lb = p["sword_L"] * 0.74
        bw = snap(max(0.055 * p["sword_L"] + 0.01, 0.04), 0.002)
        bt = snap(max(0.014, 2.0 * f), 0.001)
        bp.add(PartSpec("blades" + sfx, "blade", "top_rail", "metal", {"type": "box", "size": [bw, bt, round(Lb, 4)]},
                        attach="lean_on_rail", pre=T(xs, 0, 0), details=cuts("z", min(lv["cuts"], 3), 0.2, 0.8),
                        arrays=arr, world=lean))
        gw = snap(min(3.6 * bw, 0.8 * pitch), 0.005)
        gt = snap(bt + 0.016, 0.002)
        gh = snap(max(0.03, 2.5 * f), 0.002)
        gdet = []
        w = fit(max(f, 0.2 * gh), min(gh, gt), f)
        if lv["bevel"] and w:
            gdet.append(("bevel", {"edges": "all", "width": w, "segments": 1}))
        bp.add(PartSpec("guards" + sfx, "crossguard", "blades" + sfx, "metal" if not p["accent"] else "gold",
                        {"type": "box", "size": [gw, gt, gh]}, attach="sunk_on_top", pre=T(xs, 0, Lb - 0.5 * gh),
                        details=gdet, arrays=arr, world=lean))
        dg = snap(max(0.03, 0.6 * bw), 0.002)
        if abs(dg - gt) < 0.006:                      # grip flats must not share the guard's faces
            dg = snap(gt + 0.008, 0.002)
        lg = snap(0.2 * p["sword_L"], 0.005)
        bp.add(PartSpec("grips" + sfx, "grip", "guards" + sfx, "grip", {"type": "cyl", "segments": seg, "size": [dg, dg, lg]},
                        attach="sunk_on_top", pre=T(xs, 0, Lb + 0.3 * gh), arrays=arr, world=lean))
        dpm = snap(1.7 * dg, 0.002)
        s, r = lv["ball"]
        bp.add(PartSpec("pommels" + sfx, "pommel", "grips" + sfx, "gold" if p["accent"] else "metal",
                        {"type": "uvsphere", "segments": s, "rings": r, "size": [dpm, dpm, dpm]}, attach="sunk_on_top",
                        pre=T(xs, 0, Lb + 0.3 * gh + lg - 0.25 * dpm), arrays=arr, world=lean))
        colours_used += ["metal", "grip"] + (["gold"] if p["accent"] else [])
        return Lb + 0.3 * gh + lg + 0.75 * dpm, bt / 2
    # axe
    L = p["axe_L"]
    bp.add(PartSpec("hafts" + sfx, "haft", "top_rail", "shaft", {"type": "cyl", "segments": seg, "size": [ds, ds, L]},
                    attach="lean_on_rail", pre=T(xs, 0, 0), details=cuts("z", lv["cuts"], 0.1, 0.8),
                    arrays=arr, world=lean))
    ew = snap(min(2.0 * ds, 0.5 * pitch), 0.002)
    ed = snap(2.4 * ds, 0.002)
    eh = snap(max(0.1, 3 * ds), 0.005)
    ze = L - 0.03 - eh
    bp.add(PartSpec("eyes" + sfx, "axe_eye", "hafts" + sfx, "metal", {"type": "box", "size": [ew, ed, eh]},
                    attach="round_haft", pre=T(xs, 0, ze), arrays=arr, world=lean))
    bl = snap(0.17 * L, 0.005)
    bh = snap(max(1.5 * eh, 0.14), 0.005)
    bth = snap(max(0.55 * ew, 0.012, 2.0 * f), 0.002)
    sink = 0.01
    y0 = -ed / 2 + sink - bl                   # blade from the edge (min y) back into the eye
    bp.add(PartSpec("axe_blades" + sfx, "axe_blade", "eyes" + sfx, "metal", {"type": "box", "size": [bth, round(bl, 4), bh]},
                    attach="sunk_in_eye", pre=T(xs, y0 + bl / 2, ze + eh / 2 - bh / 2),
                    details=[("taper", {"axis": "y", "factor": 0.55})], arrays=arr, world=lean))
    colours_used += ["shaft", "metal"]
    return L, ds / 2


def _blueprint(p, budget, lv):
    W, u, a = p["W"], p["u"], p["alpha"]
    types, counts = p["types"], p["counts"]
    lengths = {"spear": p["spear_L"], "sword": p["sword_L"], "axe": p["axe_L"]}
    Lmin = min(lengths[t] for t in types)
    Lmax = max(lengths[t] for t in types)
    ca = np.cos(np.radians(a))
    f = feature_floor(float(np.linalg.norm([W + 0.6, 1.0, Lmax * ca + 0.3])))
    bp = Blueprint(KIND, budget, p["colours"])
    used = ["frame", "rail"]
    Xu = W / 2 - u / 2                                   # upright centres
    fh = snap(p["feet_h"], 0.005)
    fw = snap(u + 0.03, 0.005)
    rh = snap(p["rail_h"], 0.005)
    rd = snap(0.6 * u, 0.005)
    bh = snap(max(0.07, 1.2 * fh), 0.005)               # butt rail height
    zbt = fh + bh                                        # butt rail top
    z0 = zbt - 0.55 * bh                                 # butts' centre line height
    rel = 0.62 * Lmin * ca if "sword" not in types else min(0.62 * Lmin * ca, 0.5 * p["sword_L"] * ca)
    zr_top = snap(z0 + max(rel, 0.4), 0.005)             # top rail's top edge
    zr = zr_top - rh
    Hu = snap(zr_top + p["upright_extra"] - (fh - 0.01), 0.005)
    halves = {"spear": p["ds"] / 2, "axe": p["ds"] / 2, "sword": snap(max(0.014, 2.0 * f), 0.001) / 2}
    y0s = [_lean_y(-rd / 2, zr_top, z0, a, halves[t]) for t in types]
    yb = 0.5 * (min(y0s) + max(y0s))
    bd = snap(max(0.07, max(y0s) - min(y0s) + 2 * max(halves.values()) / ca + 0.03), 0.005)
    y_front = yb - bd / 2 - 0.04
    y_back = u / 2 + 0.05
    Df = snap(y_back - y_front, 0.01)
    yf = y_back - Df / 2

    # feet + uprights + rails ----------------------------------------------------------------------------------------
    w = fit(max(f, 0.15 * fh), fh, f)
    fdet = [("bevel", {"edges": "top_ring", "width": w, "segments": lv["bevel"]})] if lv["bevel"] and w else []
    bp.add(PartSpec("feet", "foot", None, "frame", {"type": "box", "size": [fw, Df, fh]}, attach="ground",
                    pre=T(Xu, yf, 0), details=fdet, mirror_ops=["x"], world=np.eye(4)))
    udet = cuts("z", lv["rcuts"], 0.1, 0.9)
    w = fit(max(f, 0.12 * u), u, f)
    if lv["bevel"] and w:
        udet = [("bevel", {"edges": "top_ring", "width": w, "segments": lv["bevel"]})] + udet
    bp.add(PartSpec("uprights", "upright", "feet", "frame", {"type": "box", "size": [u, u, Hu]}, attach="sunk_on_foot",
                    pre=T(Xu, 0, fh - 0.01), details=udet, mirror_ops=["x"], world=np.eye(4)))
    rlen = round(2 * Xu + 0.6 * u, 4)
    rdet = []
    w = fit(max(f, 0.12 * min(rh, rd)), min(rh, rd), f)
    if lv["bevel"] and w:
        rdet.append(("bevel", {"edges": "all", "width": w, "segments": 1}))
    rdet += cuts("x", lv["rcuts"], 0.05, 0.95)
    bp.add(PartSpec("top_rail", "rail", "uprights", "rail", {"type": "box", "size": [rlen, rd, rh]},
                    attach="through_uprights", details=list(rdet), world=T(0, 0, zr)))
    blen = round(2 * Xu + fw + 0.04, 4)
    bp.add(PartSpec("butt_rail", "rail", "feet", "rail", {"type": "box", "size": [blen, bd, bh]},
                    attach="on_feet", details=list(rdet), world=T(0, yb, fh)))
    if p["mid_rail"] and zr - zbt > 0.25:
        zm = snap(zbt + 0.45 * (zr - zbt), 0.005)
        bp.add(PartSpec("mid_rail", "rail", "uprights", "rail", {"type": "box", "size": [rlen, rd, snap(0.8 * rh, 0.005)]},
                        attach="through_uprights", details=list(rdet), world=T(0, snap(0.1 * u, 0.005), zm)))
    top = fh - 0.01 + Hu
    if p["caps"]:
        if p["cap_style"] == "pyramid":
            cprim = {"type": "cone", "segments": 4, "size": [snap(1.3 * u, 0.005), snap(1.3 * u, 0.005), snap(0.7 * u, 0.005)]}
            cz = top - 0.005
        else:
            s, r = lv["ball"]
            cd = snap(1.25 * u, 0.005)
            cprim = {"type": "uvsphere", "segments": s, "rings": r, "size": [cd, cd, cd]}
            cz = top - 0.2 * cd
        bp.add(PartSpec("caps", "cap", "uprights", "gold" if p["accent"] else "frame", cprim, attach="sunk_on_top",
                        pre=T(Xu, 0, cz), mirror_ops=["x"], world=np.eye(4)))
        used.append("gold" if p["accent"] else "frame")

    # weapons ----------------------------------------------------------------------------------------------------------
    n = sum(counts)
    inner = 2 * (Xu - u / 2) - 0.04
    pitch = inner / n
    x = -inner / 2 + pitch / 2
    for i, (t, k) in enumerate(zip(types, counts)):
        lean = T(0, y0s[i], z0) @ R(-a, 0, 0)
        _group(bp, p, lv, f, t, i, x, pitch, lean, used)
        x += k * pitch

    # shield on the +x upright ------------------------------------------------------------------------------------------
    if p["shield"]:
        Dsh = snap(min(0.6, 0.75 * (Hu - 0.1), 0.38 * W + 0.1), 0.01)
        tsh = snap(max(0.025, 0.05 * Dsh), 0.005)
        zc = snap(fh - 0.01 + 0.5 * Hu + 0.06, 0.005)
        zc = max(zc, fh + 0.04 + Dsh / 2)
        xb = Xu + u / 2
        seg = lv["sh"]
        bp.add(PartSpec("shield", "shield", "uprights", "paint", {"type": "cyl", "segments": seg, "size": [Dsh, Dsh, tsh]},
                        attach="hung_on_upright", world=T(xb, 0, zc) @ R(0, 90, 0)))
        bb = snap(0.28 * Dsh, 0.005)
        bz = snap(0.5 * bb, 0.005)
        s, r = lv["ball"]
        bp.add(PartSpec("boss", "boss", "shield", "gold" if p["accent"] else "metal",
                        {"type": "uvsphere", "segments": s, "rings": r, "size": [bb, bb, bz]}, attach="front_face_sunk",
                        world=T(xb + tsh - 0.4 * bz, 0, zc) @ R(0, 90, 0)))
        used += ["paint", "gold" if p["accent"] else "metal"]
        if lv["rim"]:
            rw = snap(max(0.06 * Dsh, 3 * f), 0.005)
            ro = Dsh / 2 + 0.3 * rw
            th = snap(tsh + 0.012, 0.002)
            bp.add(PartSpec("shield_rim", "rim", "shield", "metal",
                            {"type": "torus", "segments": seg, "minor_segments": 4, "thickness": torus_thickness((ro - rw) / ro),
                             "size": [round(2 * ro, 4), round(2 * ro, 4), th]}, attach="edge_wrap",
                            world=T(xb + tsh / 2 - th / 2, 0, zc) @ R(0, 90, 0)))
            used.append("metal")
    return bp


def _fix_colours(p):
    """3-6 distinct flat colours over the used keys."""
    c = p["colours"]
    used = ["frame", "rail", "metal"]
    for t in p["types"]:
        used += ["shaft"] if t != "sword" else ["grip"]
    if p["shield"]:
        used.append("paint")
    if p["accent"]:
        used.append("gold")
    for merge, into in (("rail", "frame"), ("grip", "frame"), ("paint", "rail")):
        if len(dict.fromkeys(c[k] for k in used)) <= 6:
            break
        c[merge] = c[into]
    if len(dict.fromkeys(c[k] for k in used)) < 3:
        c["rail"] = BASE["rail"] if c["frame"] != BASE["rail"] else BASE["shaft"]
    return p


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _fix_colours(_params(rng, budget, preset))
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
