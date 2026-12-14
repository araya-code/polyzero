"""treasure_chest (medieval_fantasy): box body, flat or arched lid (closed or open 20-70 deg about the back hinge),
metal bands as a linear row on body and lid, lock plate + hasp, corner caps and side handles by mirror ops,
optional feet, rivets (2-D linear array) and a gold pile in an open chest. Width 0.4-1.2 m, 2-5 bands.

Tree: body -> lid -> (lid_bands, lid_caps, hasp); body -> (bands -> rivets, caps, handles, lock, feet, gold).
"""
import numpy as np

from ..grammar import (Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, fit_budget, hinge,
                       jitter_colour, snap, snap_angle)

KIND = "treasure_chest"
FAMILY = "medieval_fantasy"
BUDGETS = ("tiny", "small")
TAGS = ("array", "tilted", "hierarchy")

BASE = {"wood": "#8B5E3C", "lid": "#7A4E2D", "metal": "#3A3F4B", "lock": "#D9A93B", "gold": "#F2C14E",
        "feet": "#2B2D42"}

# level of detail: torus (segments, minor), lid bevel segments, cap bevel, body loopcuts, rivets per band column
LEVELS = [
    {"torus": (6, 3), "lid_seg": 1, "cap_bevel": False, "loopcuts": 0, "rivets": 0, "band_bevel": False, "lock_detail": False},
    {"torus": (8, 3), "lid_seg": 2, "cap_bevel": False, "loopcuts": 0, "rivets": 0, "band_bevel": False, "lock_detail": True},
    {"torus": (8, 4), "lid_seg": 2, "cap_bevel": True, "loopcuts": 1, "rivets": 2, "band_bevel": False, "lock_detail": True},
    {"torus": (10, 4), "lid_seg": 2, "cap_bevel": True, "loopcuts": 2, "rivets": 3, "band_bevel": True, "lock_detail": True},
    {"torus": (12, 6), "lid_seg": 2, "cap_bevel": True, "loopcuts": 3, "rivets": 4, "band_bevel": True, "lock_detail": True},
    {"torus": (16, 8), "lid_seg": 2, "cap_bevel": True, "loopcuts": 3, "rivets": 5, "band_bevel": True, "lock_detail": True},
]
START = {"tiny": 1, "small": 3}


def _params(rng, budget, preset):
    p = {}
    p["W"] = snap(draw(rng, preset, 0.8, 0.4, 1.2))
    p["D"] = snap(p["W"] * draw(rng, preset, 0.6, 0.5, 0.75))
    p["Hb"] = snap(p["D"] * draw(rng, preset, 0.75, 0.6, 1.0))
    p["arched"] = chance(rng, 0.5)
    p["Hl"] = snap(p["D"] * (draw(rng, preset, 0.4, 0.3, 0.5) if p["arched"] else draw(rng, preset, 0.2, 0.15, 0.25)))
    if preset == "plain":
        p["open"] = 0.0
    elif preset == "varied":
        p["open"] = snap_angle(rng.uniform(20, 70)) if chance(rng, 0.5) else 0.0
    else:
        p["open"] = snap_angle(rng.uniform(22.5, 67.5))
    p["bands"] = draw_int(rng, preset, 3, 2, 5)
    p["bw"] = snap(p["W"] * draw(rng, preset, 0.08, 0.06, 0.11), low=0.03)
    p["t"] = snap(p["W"] * draw(rng, preset, 0.025, 0.018, 0.035), low=0.012)
    p["caps"] = True if preset == "plain" else chance(rng, 0.7)
    p["handles"] = True if preset == "plain" else chance(rng, 0.6)
    if not (p["caps"] or p["handles"]):
        p["handles"] = True  # the kind always carries a mirror op
    p["lid_bands"] = True if preset == "plain" else chance(rng, 0.8)
    p["lid_caps"] = (not p["arched"]) and p["caps"] and (preset != "plain" and chance(rng, 0.6))
    p["hasp"] = True if preset == "plain" else chance(rng, 0.7)
    p["feet"] = False if preset == "plain" else chance(rng, 0.4)
    p["gold"] = p["open"] >= 37.5 and chance(rng, 0.7 if preset == "hard" else 0.5)
    p["rivets_on"] = budget != "tiny" and (preset != "plain" or chance(rng, 0.5))
    # palette: hard keeps the lock in its own small colour; elsewhere it may share the gold
    colours = {k: jitter_colour(rng, v, 0.0 if preset == "plain" else 0.12) for k, v in BASE.items()}
    if preset != "hard" and chance(rng, 0.5):
        colours["lock"] = colours["gold"]
    if chance(rng, 0.5):
        colours["lid"] = colours["wood"]
    p["colours"] = colours
    return p


def _apart(width, other, gap=0.012):
    """A width whose side faces never share a plane with a centred part of width `other` (flush rule)."""
    return width if abs(width - other) >= gap else other + gap


def _blueprint(p, budget, lv):
    W, D, Hb, Hl, t, bw = p["W"], p["D"], p["Hb"], p["Hl"], p["t"], p["bw"]
    diag = float(np.linalg.norm([W + 2 * t, D + 2 * t, Hb + Hl * 2]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])
    fh = snap(0.08 * Hb, low=max(0.02, f)) if p["feet"] else 0.0
    body_details = [("loopcut", {"axis": "z", "position": round((k + 1) / (lv["loopcuts"] + 1), 4)})
                    for k in range(lv["loopcuts"])]
    bp.add(PartSpec("body", "body", None, "wood", {"type": "box", "size": [W, D, Hb]},
                    details=body_details, world=T(0, 0, fh)))

    # lid: snapped to the body's top face (closed) or to its back top edge (hinge, open)
    bev = max(f, min(0.45 * Hl, 0.3 * D))
    lid_details = [("bevel", {"edges": "top_ring", "width": bev, "segments": lv["lid_seg"]})] if p["arched"] else []
    if p["open"]:
        lid_pose = hinge((0, D / 2, Hb), (-p["open"], 0, 0), (0, D / 2, 0))
        attach = "hinge_edge"
    else:
        lid_pose = T(0, 0, Hb)
        attach = "top_face"
    bp.add(PartSpec("lid", "lid", "body", "lid", {"type": "box", "size": [W, D, Hl]}, attach=attach,
                    details=lid_details, local=lid_pose))

    # bands: linear row along x, wrapping the body (and the lid)
    lw, lh = snap(0.14 * W, low=0.04), snap(0.28 * Hb, low=0.04)
    zl = Hb - 0.06 * Hb - lh
    lw = _apart(lw, bw)
    cap = snap(0.09 * W, low=max(0.03, f)) if (p["caps"] or p["lid_caps"]) else 0.0
    margin = max(cap + 0.02, 0.08 * W)
    n = p["bands"]
    x0 = -W / 2 + margin + bw / 2
    g = max(f, snap(0.03 * Hb, 0.005))  # bands and caps stop short of the body's top/bottom planes (never flush)
    dx = (W - 2 * margin - bw) / (n - 1)
    band_details = [("bevel", {"edges": "all", "width": max(f, 0.15 * t), "segments": 1})] if lv["band_bevel"] else []
    bp.add(PartSpec("bands", "band", "body", "metal", {"type": "box", "size": [bw, D + 2 * t, Hb - 2 * g]},
                    attach="wrap_body", pre=T(x0, 0, g), details=list(band_details),
                    arrays=[{"mode": "linear", "count": n, "offset": [dx, 0.0, 0.0]}]))
    if p["lid_bands"]:
        ld = [("bevel", {"edges": "top_ring", "width": bev + 0.5 * t, "segments": lv["lid_seg"]})] if p["arched"] else []
        bp.add(PartSpec("lid_bands", "band", "lid", "metal", {"type": "box", "size": [bw + max(0.008, f), D + 2 * t, Hl + t - g]},
                        attach="wrap_lid", pre=T(x0, 0, g), details=ld,
                        arrays=[{"mode": "linear", "count": n, "offset": [dx, 0.0, 0.0]}]))
    if p["rivets_on"] and lv["rivets"]:
        rd = snap(0.45 * bw, low=max(0.012, 2 * f))
        rh = max(snap(0.8 * t, low=f), f)
        nz = lv["rivets"]
        z0 = g + 0.12 * Hb
        dz = (min(0.85 * Hb, zl - 0.8 * rd) - z0) / max(nz - 1, 1)  # rows stay below the lock plate
        arrays = [{"mode": "linear", "count": n, "offset": [dx, 0.0, 0.0]}]
        if nz > 1:
            arrays.append({"mode": "linear", "count": nz, "offset": [0.0, 0.0, dz]})
        sink = 0.3 * rh
        bp.add(PartSpec("rivets", "rivet", "bands", "metal",
                        {"type": "cyl", "segments": 6, "size": [rd, rd, rh]}, attach="band_face",
                        pre=T(x0, -D / 2 - t + sink, z0) @ R(90, 0, 0),
                        arrays=arrays, mirror_ops=["y"], world=T(0, 0, fh)))

    # corner caps: one cap at (+x, -y), copied by mirror ops x and y
    if p["caps"]:
        hc = snap(0.22 * Hb, low=cap)
        cs = cap + t
        cd = [("bevel", {"edges": "top_ring", "width": max(f, 0.15 * cs), "segments": 1})] if lv["cap_bevel"] else []
        bp.add(PartSpec("caps", "corner_cap", "body", "metal", {"type": "box", "size": [cs, cs, hc]},
                        attach="corner_wrap", pre=T(W / 2 - cap + cs / 2, -(D / 2 - cap + cs / 2), g),
                        details=cd, mirror_ops=["x", "y"]))
    if p["lid_caps"]:
        hc = snap(0.5 * Hl, low=cap)
        cs = cap + t
        bp.add(PartSpec("lid_caps", "corner_cap", "lid", "metal", {"type": "box", "size": [cs, cs, hc]},
                        attach="corner_wrap", pre=T(W / 2 - cap + cs / 2, -(D / 2 - cap + cs / 2), Hl + 0.6 * t - hc),
                        mirror_ops=["x", "y"]))

    # side handles: torus ring flat on the +x side face, mirror op x
    if p["handles"]:
        seg, minor = lv["torus"]
        dh = snap(0.32 * D, low=0.06)
        th = max(f, round(0.25 * dh, 4))
        zh = min(0.62 * Hb, Hb - dh / 2 - 0.02)
        bp.add(PartSpec("handles", "handle", "body", "metal",
                        {"type": "torus", "segments": seg, "minor_segments": minor, "thickness": 0.25,
                         "size": [dh, dh, th]}, attach="side_face",
                        pre=T(W / 2 - 0.4 * th, 0, zh) @ R(0, 90, 0), mirror_ops=["x"]))

    # lock plate on the body's front face (sticks out past a centre band)
    tl = t + max(0.02, 2.5 * f)  # the lock stands proud of a centre band; its recess stays in front of it
    lock_details = []
    if lv["lock_detail"]:
        lock_details = [("extrude", {"faces": "side_-y", "distance": -0.4 * (tl - t), "inset": max(f, 0.25 * lw)})]
    bp.add(PartSpec("lock", "lock", "body", "lock", {"type": "box", "size": [lw, tl, lh]}, attach="front_face",
                    details=lock_details, local=T(0, -D / 2 - tl / 2, zl)))
    if p["hasp"]:
        front = Hl - (bev if p["arched"] else 0.0)
        hh = snap(max(0.45 * front, 2 * f), low=0.02)
        hw = _apart(snap(0.08 * W, low=0.03), bw + max(0.008, f))
        hd = [("inset", {"faces": "side_-y", "width": max(f, 0.15 * min(hw, hh))})] if lv["lock_detail"] else []
        ht = tl + 0.004
        bp.add(PartSpec("hasp", "lock", "lid", "lock", {"type": "box", "size": [hw, ht, hh]},
                        attach="front_face", details=hd, local=T(0, -D / 2 - ht / 2, 0.12 * front + 1.5 * g)))
    if p["feet"]:
        fs = snap(0.1 * W, low=0.03)
        bp.add(PartSpec("feet", "foot", "body", "feet", {"type": "box", "size": [fs, fs, fh]}, attach="bottom_face",
                        pre=T(W / 2 - fs / 2 - 0.02 * W, -(D / 2 - fs / 2 - 0.02 * D), -fh), mirror_ops=["x", "y"]))
    if p["gold"]:
        gh = snap(min(0.3 * D, 0.4 * D * np.tan(np.radians(p["open"]))), low=0.03)
        bp.add(PartSpec("gold", "treasure", "body", "gold",
                        {"type": "icosphere", "subdiv": 1, "size": [snap(0.55 * W), snap(0.45 * D), gh]},
                        attach="top_face_sunk", local=T(0, -0.08 * D, Hb - 0.3 * gh)))
    return bp


def sample(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, _, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog


def blueprint(rng, budget, preset, cfg=None):
    """(Program, Blueprint): the roles and attachment rules travel with the blueprint."""
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
