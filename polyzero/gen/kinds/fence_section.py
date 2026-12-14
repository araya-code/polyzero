"""fence_section (buildings_structures): a straight run of 3-10 posts (linear array) with 1-3 rails, either
post-and-rail (rails through the posts) or a picket fence (rails on the posts' front faces, a linear row of thin
pickets on the rails, optional pointed tips); optional post caps. 2-8 m long, 0.6-2 m tall.

Tree: posts -> rails -> pickets -> tips; posts -> caps. (The optional gate of the kind list is not generated.)
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, T, chance, draw, draw_int, feature_floor, fit_budget, jitter_colour, snap

KIND = "fence_section"
FAMILY = "buildings_structures"
BUDGETS = ("tiny", "small")
TAGS = ("array", "thin", "open_frame")

BASE = {"post": "#8B5E3C", "rail": "#A9714B", "picket": "#EDE6D6", "cap": "#3A3F4B", "tip": "#EDE6D6",
        "paint": "#B23A3A", "stain": "#5C3D26"}

LEVELS = [
    {"post_bevel": 0, "post_cuts": 0, "rail_bevel": False, "rail_cuts": 0, "picket_bevel": False, "plinth": False, "cap_bevel": False},
    {"post_bevel": 1, "post_cuts": 0, "rail_bevel": False, "rail_cuts": 0, "picket_bevel": False, "plinth": False, "cap_bevel": False},
    {"post_bevel": 1, "post_cuts": 1, "rail_bevel": True, "rail_cuts": 0, "picket_bevel": False, "plinth": True, "cap_bevel": False},
    {"post_bevel": 2, "post_cuts": 1, "rail_bevel": True, "rail_cuts": 1, "picket_bevel": True, "plinth": True, "cap_bevel": True},
    {"post_bevel": 2, "post_cuts": 3, "rail_bevel": True, "rail_cuts": 3, "picket_bevel": True, "plinth": True, "cap_bevel": True},
    {"post_bevel": 2, "post_cuts": 5, "rail_bevel": True, "rail_cuts": 5, "picket_bevel": True, "plinth": True, "cap_bevel": True},
    {"post_bevel": 2, "post_cuts": 7, "rail_bevel": True, "rail_cuts": 7, "picket_bevel": True, "plinth": True, "cap_bevel": True},
    {"post_bevel": 2, "post_cuts": 9, "rail_bevel": True, "rail_cuts": 11, "picket_bevel": True, "plinth": True, "cap_bevel": True},
    {"post_bevel": 2, "post_cuts": 13, "rail_bevel": True, "rail_cuts": 15, "picket_bevel": True, "plinth": True, "cap_bevel": True},
]
START = {"tiny": 1, "small": 4}


def _params(rng, budget, preset):
    p = {}
    p["L"] = snap(draw(rng, preset, 4.0, 2.0, 8.0), 0.05)
    p["H"] = snap(draw(rng, preset, 1.1, 0.6, 2.0))
    canon_n = int(np.clip(round(p["L"] / 1.6) + 1, 3, 10))
    hi_n = int(np.clip(p["L"] / 0.55 + 1, 3, 10))
    p["n"] = canon_n if preset == "plain" else int(rng.integers(3, hi_n + 1))
    if budget == "tiny":
        p["n"] = min(p["n"], 8)
    p["post"] = snap(draw(rng, preset, 0.1, 0.07, 0.16) * (0.8 + 0.2 * p["H"]), low=0.06)
    p["pickets"] = chance(rng, 0.5)
    if preset == "hard":
        p["rails"] = int(rng.integers(2, 4))       # >= 2 rails: the bays are closed frames
    elif p["pickets"]:
        p["rails"] = 2 if preset == "plain" else int(rng.integers(2, 4))
    else:
        p["rails"] = draw_int(rng, preset, 2, 1, 3)
    thin = preset == "hard"
    p["rail_h"] = snap(p["H"] * draw(rng, preset, 0.08, 0.05, 0.11) * (0.7 if thin else 1.0), low=0.04)
    p["rail_d"] = snap(p["post"] * draw(rng, preset, 0.45, 0.3, 0.6), low=0.025)
    p["picket_w"] = snap(draw(rng, preset, 0.08, 0.05, 0.12), low=0.04)
    p["picket_d"] = snap(draw(rng, preset, 0.025, 0.015, 0.035), low=0.015)
    p["picket_gap"] = draw(rng, preset, 0.07, 0.04, 0.14)
    p["picket_h"] = draw(rng, preset, 0.95, 0.8, 1.1)
    p["tips"] = p["pickets"] and (preset == "plain" or chance(rng, 0.6))
    p["caps"] = True if preset != "varied" else chance(rng, 0.5)
    p["max_pickets"] = 12 if budget == "tiny" else 32
    p["cap_style"] = "pyramid" if chance(rng, 0.5) else "block"
    colours = {k: jitter_colour(rng, v, 0.0 if preset == "plain" else 0.12) for k, v in BASE.items()}
    if not p["pickets"] or chance(rng, 0.4):
        colours["picket"] = colours["rail"]
    colours["tip"] = colours["picket"] if preset != "hard" or chance(rng, 0.5) else colours["paint"]
    if preset == "hard" and colours["tip"] != colours["paint"]:
        colours["cap"] = colours["paint"]           # a small colour part of its own
    used = ["post", "rail"] + (["picket"] if p["pickets"] else []) + (["tip"] if p["tips"] else []) \
        + (["cap"] if p["caps"] else [])
    if len(dict.fromkeys(colours[k] for k in used)) < 3:  # three flat colours at least
        if not p["caps"]:
            p["caps"] = True
            used.append("cap")
        for k, alt in (("rail", "stain"), ("picket", "picket"), ("cap", "paint")):
            if len(dict.fromkeys(colours[u] for u in used)) >= 3:
                break
            colours[k] = jitter_colour(rng, BASE[alt], 0.0 if preset == "plain" else 0.12)
            if p["tips"] and k == "picket" and colours["tip"] != colours["paint"]:
                colours["tip"] = colours["picket"]
    p["colours"] = colours
    return p


def _fit(width, extent, f):
    """A bevel/inset width that leaves a face at least 1.5 f wide across `extent`, or None (skip the detail)."""
    return round(width, 4) if extent - 2 * width >= 1.5 * f else None


def _blueprint(p, budget, lv):
    L, H, n, ps = p["L"], p["H"], p["n"], p["post"]
    diag = float(np.linalg.norm([L + ps, ps + 0.2, H * 1.2]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])
    s = L / (n - 1)

    post_details = []
    if lv["post_bevel"]:
        w = _fit(max(f, 0.12 * ps), ps, f)
        if w:
            post_details.append(("bevel", {"edges": "top_ring", "width": w, "segments": lv["post_bevel"]}))
    plinth = 0.0
    inset = _fit(max(f, 0.18 * ps), ps, f)
    if lv["plinth"] and p["caps"] and inset and not post_details:
        plinth = max(f, snap(0.08 * ps, 0.005))
        post_details.append(("extrude", {"faces": "top", "distance": plinth, "inset": inset}))
    post_details += [("loopcut", {"axis": "z", "position": round((k + 1) / (lv["post_cuts"] + 1), 4)})
                     for k in range(lv["post_cuts"])]
    bp.add(PartSpec("posts", "post", None, "post", {"type": "box", "size": [ps, ps, H]}, attach="ground",
                    pre=T(-L / 2, 0, 0), details=post_details,
                    arrays=[{"mode": "linear", "count": n, "offset": [s, 0.0, 0.0]}]))

    if p["caps"]:
        cw = snap(1.35 * ps, 0.005)
        ch = snap(0.7 * ps if p["cap_style"] == "pyramid" else 0.35 * ps, 0.005, low=max(0.02, f))
        prim = ({"type": "cone", "segments": 4, "size": [cw, cw, ch]} if p["cap_style"] == "pyramid"
                else {"type": "box", "size": [cw, cw, ch]})
        w = _fit(max(f, 0.2 * ch), ch, f)
        cd = [("bevel", {"edges": "top_ring", "width": w, "segments": 1})] \
            if lv["cap_bevel"] and p["cap_style"] == "block" and w else []
        bp.add(PartSpec("caps", "post_cap", "posts", "cap", prim, attach="top_face",
                        pre=T(-L / 2, 0, H + plinth), details=cd,
                        arrays=[{"mode": "linear", "count": n, "offset": [s, 0.0, 0.0]}], world=np.eye(4)))

    # rails: through the posts (post-and-rail) or on the posts' front faces (picket fence)
    k, rh, rd = p["rails"], p["rail_h"], p["rail_d"]
    if p["pickets"]:
        z_lo, z_hi = 0.22 * H, 0.78 * H
        y_rail = -ps / 2 - rd / 2
        x_half = L / 2 + 0.4 * ps
        attach = "front_face"
    else:
        z_lo, z_hi = (0.3 * H, 0.82 * H) if k > 1 else (0.75 * H, 0.75 * H)
        y_rail = 0.0
        x_half = L / 2 + 0.3 * ps     # rail ends are buried inside the end posts
        attach = "through"
    z0 = z_lo - rh / 2
    rail_details = []
    w = _fit(max(f, 0.12 * min(rh, rd)), min(rh, rd), f)
    if lv["rail_bevel"] and w:
        rail_details.append(("bevel", {"edges": "all", "width": w, "segments": 1}))
    rail_details += [("loopcut", {"axis": "x", "position": round((j + 1) / (lv["rail_cuts"] + 1), 4)})
                     for j in range(lv["rail_cuts"])]
    arrays = [{"mode": "linear", "count": k, "offset": [0.0, 0.0, (z_hi - z_lo) / (k - 1)]}] if k > 1 else []
    rail_prim = {"type": "box", "size": [2 * x_half, rd, rh]}
    if arrays:
        bp.add(PartSpec("rails", "rail", "posts", "rail", rail_prim, attach=attach, pre=T(0, y_rail, z0),
                        details=rail_details, arrays=arrays, world=np.eye(4)))
    else:
        bp.add(PartSpec("rails", "rail", "posts", "rail", rail_prim, attach=attach, details=rail_details,
                        world=T(0, y_rail, z0)))

    if p["pickets"]:
        pw, pd = p["picket_w"], p["picket_d"]
        pitch = max(pw + p["picket_gap"], (L + 0.6 * ps - pw) / (p["max_pickets"] - 1))
        m = int(np.clip(np.floor((L + 0.6 * ps - pw) / pitch) + 1, 2, p["max_pickets"]))
        span = (m - 1) * pitch
        hp = snap(H * p["picket_h"], 0.01)
        zb = snap(0.05 * H, 0.01)
        yp = -ps / 2 - rd - pd / 2
        pdets = []
        w = _fit(max(f, 0.2 * pd), pd, f)
        if lv["picket_bevel"] and not p["tips"] and w:
            pdets.append(("bevel", {"edges": "top_ring", "width": w, "segments": 1}))
        bp.add(PartSpec("pickets", "picket", "rails", "picket", {"type": "box", "size": [pw, pd, hp - zb]},
                        attach="front_face", pre=T(-span / 2, yp, zb), details=pdets,
                        arrays=[{"mode": "linear", "count": m, "offset": [pitch, 0.0, 0.0]}], world=np.eye(4)))
        if p["tips"]:
            th = snap(max(0.8 * pw, 0.06 * H), 0.01)
            bp.add(PartSpec("tips", "picket_tip", "pickets", "tip", {"type": "cone", "segments": 4,
                                                                      "size": [pw, pd, th]},
                            attach="top_face", pre=T(-span / 2, yp, hp),
                            arrays=[{"mode": "linear", "count": m, "offset": [pitch, 0.0, 0.0]}], world=np.eye(4)))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
