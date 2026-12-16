"""cauldron (medieval_fantasy): a round iron pot, 0.35-0.85 m wide, on 3-4 short feet (radial array; splayed legs,
blocks or balls), a raised rim (square-section torus sunk round the pot's shoulder), an optional brew surface
inside the rim (cyl pots), a handle (a bail: two uprights in the rim + a grip; or two ring ears on the rim), and an
optional cooking tripod: a fire-log ring under the pot (radial array of logs rising toward the centre, inner ends in
the pot's underside), three tilted poles (radial array) lashed at an apex, and a chain from the bail grip up to the
apex (tiny: a rod; small: interlocking links, two linear arrays at right angles). 0.4-1.5 m tall.

Pot styles: "sphere" (uvsphere, the rim round its upper ring, the dome inside the rim) and "cyl" (tapered cylinder,
bevelled bottom, the rim on its top edge).
Tree: pot -> feet; pot -> logs; pot -> rim -> brew; rim -> ears; rim -> uprights -> grip -> chain | chain_b ->
chain_a; chain top -> apex -> poles.
Flush rule: every joint is a sink (feet, logs and the rim into the pot, uprights into the rim, poles into the apex,
links into each other by 2 mm) or a stacked contact (brew on the cyl pot's top); box thicknesses differ where boxes
meet. Ground: feet, logs and poles are each placed so their lowest kernel vertex is at z = 0.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, feature_floor, fit_budget, snap
from ..parts_medieval_a import cuts, distinct, lowest, palette, prim_verts, ray_z, rz, torus_thickness

KIND = "cauldron"
FAMILY = "medieval_fantasy"
BUDGETS = ("tiny", "small")
TAGS = ("array", "tilted", "thin", "axisym", "open_frame", "hierarchy")

BASE = {"pot": "#3A3F4B", "rim": "#5C626E", "brew": "#6BBF59", "metal": "#8A8F98", "ear": "#8A8F98",
        "wood": "#8B5E3C", "lash": "#C9A66B"}
BREWS = ("#6BBF59", "#8E5CC2", "#D9483B", "#E8C547", "#4FA3D9")
POTS = ("#3A3F4B", "#2B2D33", "#5B4636", "#4A4F5A")
ACCENT = ("#C9A66B", "#B08D57", "#D9A93B")

# pot: (segments, rings); ring: rim/brew segments; foot/log/pole/link segments; cuts on the cyl pot
LEVELS = [
    {"pot": (8, 4), "ring": 8, "foot": 4, "log": 5, "pole": 4, "link": 6, "cuts": 0, "bevel": 0},
    {"pot": (8, 6), "ring": 8, "foot": 4, "log": 6, "pole": 4, "link": 6, "cuts": 0, "bevel": 1},
    {"pot": (12, 6), "ring": 12, "foot": 6, "log": 6, "pole": 6, "link": 6, "cuts": 1, "bevel": 1},
    {"pot": (12, 8), "ring": 12, "foot": 6, "log": 8, "pole": 6, "link": 8, "cuts": 1, "bevel": 1},
    {"pot": (16, 8), "ring": 16, "foot": 8, "log": 8, "pole": 6, "link": 8, "cuts": 2, "bevel": 2},
    {"pot": (16, 12), "ring": 16, "foot": 8, "log": 8, "pole": 8, "link": 8, "cuts": 3, "bevel": 2},
    {"pot": (16, 14), "ring": 16, "foot": 8, "log": 8, "pole": 8, "link": 8, "cuts": 5, "bevel": 2},
    {"pot": (16, 16), "ring": 16, "foot": 8, "log": 8, "pole": 8, "link": 8, "cuts": 8, "bevel": 2},
]
START = {"tiny": 1, "small": 3}


def _params(rng, budget, preset):
    p = {}
    p["style"] = "sphere" if preset == "plain" else str(rng.choice(["sphere", "cyl"], p=[0.55, 0.45]))
    p["D"] = snap(draw(rng, preset, 0.55, 0.35, 0.85))
    p["Hp"] = p["D"] * (draw(rng, preset, 0.85, 0.75, 0.95) if p["style"] == "sphere" else
                        draw(rng, preset, 0.72, 0.6, 0.9))
    p["taper"] = draw(rng, preset, 0.85, 0.72, 0.95)
    p["rim_h"] = draw(rng, preset, 0.09, 0.06, 0.12)
    p["rim_w"] = draw(rng, preset, 0.08, 0.06, 0.11)
    p["nf"] = 3 if preset == "plain" else int(rng.choice([3, 4]))
    p["foot"] = "leg" if preset == "plain" else str(rng.choice(["leg", "block", "ball"], p=[0.5, 0.25, 0.25]))
    p["clear"] = draw(rng, preset, 0.16, 0.1, 0.24)       # pot bottom above the ground / D
    p["splay"] = draw(rng, preset, 14.0, 0.0, 25.0) if p["foot"] != "ball" else 0.0
    if preset == "hard":
        tripod = chance(rng, 0.55)
    elif preset == "plain":
        tripod = chance(rng, 0.35)
    else:
        tripod = chance(rng, 0.5)
    p["tripod"] = tripod
    if tripod or preset == "plain":
        p["handle"] = "bail"
    elif preset == "hard":
        p["handle"] = str(rng.choice(["none", "ears"], p=[0.5, 0.5]))   # bare pots: near-axisymmetric
        if p["foot"] == "leg":
            p["splay"] = min(p["splay"], 8.0)
    else:
        p["handle"] = str(rng.choice(["bail", "ears", "none"], p=[0.45, 0.35, 0.2]))
    p["bail_h"] = draw(rng, preset, 0.42, 0.3, 0.55)
    p["brew"] = p["style"] == "cyl" and ((preset == "hard" and chance(rng, 0.8)) or
                                         (preset == "varied" and chance(rng, 0.5)))
    p["logs_extra"] = 0 if preset == "plain" else int(rng.integers(0, 2))
    p["log_tilt"] = draw(rng, preset, 18.0, 12.0, 26.0)
    p["H"] = draw(rng, preset, 1.35, 1.15, 1.5)            # tripod height target (m)
    p["spread"] = draw(rng, preset, 1.0, 0.9, 1.3)
    c = palette(rng, BASE, preset, 0.1)
    if preset != "plain":
        c["pot"] = palette(rng, {"p": str(rng.choice(POTS))}, preset, 0.06)["p"]
        c["brew"] = palette(rng, {"b": str(rng.choice(BREWS))}, preset, 0.06)["b"]
        c["rim"] = c["pot"] if chance(rng, 0.35) else c["rim"]
        c["ear"] = c["metal"]
    if preset == "hard":   # chain + bail, or the ears: a colour of their own (small-colour parts)
        c["metal"] = palette(rng, {"m": str(rng.choice(ACCENT))}, preset, 0.05)["m"]
        c["ear"] = c["metal"]
        if c["lash"] == c["metal"]:
            c["lash"] = c["wood"]
    p["colours"] = c
    used = ["pot", "rim"] + (["metal"] if p["handle"] == "bail" else ["ear"] if p["handle"] == "ears" else []) \
        + (["brew"] if p["brew"] else []) + (["wood", "lash"] if tripod else [])
    if distinct(c, used) < 3:
        c["rim"] = BASE["rim"] if c["pot"] != BASE["rim"] else "#7A808C"
    if distinct(c, used) < 3:
        if p["style"] == "cyl":
            p["brew"] = True
            used.append("brew")
        else:
            p["handle"] = "ears"
            used.append("ear")
            c["ear"] = palette(rng, {"m": BASE["lash"]}, preset, 0.05)["m"]
    return p


def _rim_ring(pot_prim, m, n):
    """(z, flat radius) of the sphere pot's highest vertex ring at <= 62 deg latitude: where the rim goes."""
    v = prim_verts(pot_prim, m)
    zs = np.unique(np.round(v[:, 2], 9))
    lo, hi = float(zs.min()), float(zs.max())
    best = None
    for z in zs[1:-1]:
        lat = np.degrees(np.arcsin(np.clip((z - (lo + hi) / 2) / ((hi - lo) / 2), -1, 1)))
        if lat <= 62.0:
            best = float(z)
    ring = v[np.abs(v[:, 2] - best) < 1e-7]
    return best, float(np.linalg.norm(ring[:, :2], axis=1).max()) * np.cos(np.pi / n)


def _ground(prim, pre):
    """Move `pre` in z so the placed prim's lowest vertex is at z = 0."""
    return T(0, 0, -lowest(prim, pre)) @ pre


def _surface(prim, m, r, count, offset=0.0):
    """Highest lower-surface z of the pot along vertical lines at radius r, one per radial copy."""
    out = []
    for a in np.radians(offset + np.arange(count) * 360.0 / count):
        hit = ray_z(prim, m, r * np.cos(a), r * np.sin(a))
        if hit is not None:
            out.append(hit[0])
    return max(out) if out else float(m[2, 3])


def _arrayed(name, role, parent, colour, prim, attach, pre, count, offset, world=None):
    """A linear array along z of `count` copies; one copy is a plain posed part (no pre without an array)."""
    if count > 1:
        return PartSpec(name, role, parent, colour, prim, attach=attach, pre=pre,
                        arrays=[{"mode": "linear", "count": count, "offset": [0.0, 0.0, round(offset, 4)]}],
                        world=np.eye(4) if world is None else world)
    return PartSpec(name, role, parent, colour, prim, attach=attach, world=pre)


def _blueprint(p, budget, lv):
    D, style = p["D"], p["style"]
    tripod = p["tripod"]
    span = D * (2.8 if tripod else 1.3)
    f = feature_floor(float(np.linalg.norm([span, span, p["H"] if tripod else 1.6 * D])))
    bp = Blueprint(KIND, budget, p["colours"])
    n, rings = lv["pot"]
    zb = snap(p["clear"] * D, 0.005)

    # pot --------------------------------------------------------------------------------------------------------
    Hp = snap(p["Hp"], 0.005)
    if style == "sphere":
        prim = {"type": "uvsphere", "segments": n, "rings": rings, "size": [D, D, Hp]}
        details = []
    else:
        prim = {"type": "cyl", "segments": n, "size": [D, D, Hp]}
        details = [("taper", {"axis": "z", "factor": round(p["taper"], 4)})]
        if lv["bevel"]:
            details.append(("bevel", {"edges": "bottom_ring", "width": round(max(f, 0.08 * D), 4),
                                      "segments": lv["bevel"]}))
        details += cuts("z", lv["cuts"], 0.2, 0.7)
    pot_m = T(0, 0, zb)
    bp.add(PartSpec("pot", "body", None, "pot", prim, attach="on_feet", details=details, world=pot_m))
    top = zb + Hp
    if style == "sphere":
        z_ring, r_flat = _rim_ring(prim, pot_m, n)
    else:
        z_ring, r_flat = top, p["taper"] * D / 2

    # rim --------------------------------------------------------------------------------------------------------
    hr = snap(p["rim_h"] * D, 0.002, low=3 * f)
    if style == "sphere":
        hr = snap(max(hr, (top + max(0.01, 0.15 * hr) - z_ring) / 0.6), 0.002)
    z_rb = z_ring - 0.4 * hr
    r_in = 0.9 * r_flat
    w = max(p["rim_w"] * D, 0.2 * r_flat, 3 * f)
    r_out = r_in + w
    rn = lv["ring"]
    rim_prim = {"type": "torus", "segments": rn, "minor_segments": 4, "thickness": torus_thickness(r_in / r_out),
                "size": [round(2 * r_out, 4), round(2 * r_out, 4), hr]}
    bp.add(PartSpec("rim", "rim", "pot", "rim", rim_prim, attach="sunk_round_shoulder", world=T(0, 0, z_rb)))
    rim_top = z_rb + hr
    r_mid = 0.5 * (r_in + r_out)

    if p["brew"] and style == "cyl":
        bt = rim_top - 0.3 * hr
        rb = r_in + 0.35 * w
        bp.add(PartSpec("brew", "contents", "rim", "brew",
                        {"type": "cyl", "segments": rn, "size": [round(2 * rb, 4), round(2 * rb, 4), round(bt - top, 4)]},
                        attach="stacked_on_pot_top", world=T(0, 0, top)))

    # feet ---------------------------------------------------------------------------------------------------------
    nf = p["nf"]
    rf = snap(0.28 * D, 0.005)
    fd = snap(max(0.11 * D, 3 * f), 0.005)
    z_surf = zb if style == "cyl" else _surface(prim, pot_m, rf, nf)
    if p["foot"] == "ball":
        fprim = {"type": "uvsphere", "segments": 8 if lv["foot"] < 8 else 12, "rings": 4 if lv["foot"] < 8 else 6,
                 "size": [snap(1.3 * fd, 0.005), snap(1.3 * fd, 0.005), round(z_surf + 0.4 * fd, 4)]}
        fpre = _ground(fprim, T(rf, 0, 0))
    else:
        a = p["splay"]
        ca = np.cos(np.radians(a))
        z_top = z_surf + 0.45 * fd
        size = [fd, fd, round(z_top / ca, 4)] if p["foot"] == "leg" else [snap(1.2 * fd, 0.005), fd, round(z_top / ca, 4)]
        fprim = {"type": "cyl", "segments": lv["foot"], "size": size} if p["foot"] == "leg" else \
            {"type": "box", "size": size}
        for _ in range(2):
            pre = T(rf, 0, z_top) @ R(0, -a, 0) @ T(0, 0, -fprim["size"][2])
            fprim["size"][2] = round(fprim["size"][2] + lowest(fprim, pre) / ca, 4)
        fpre = _ground(fprim, T(rf, 0, z_top) @ R(0, -a, 0) @ T(0, 0, -fprim["size"][2]))
    bp.add(PartSpec("feet", "foot", "pot", "pot", fprim, attach="sunk_under", pre=fpre,
                    arrays=[{"mode": "radial", "count": nf, "axis": "z", "angle": 360}], world=np.eye(4)))

    # handle -------------------------------------------------------------------------------------------------------
    grip = None
    if p["handle"] == "bail":
        tu = snap(max(0.035 * D, 0.02, 2.5 * f), 0.002)
        tu = max(min(tu, snap(0.7 * w, 0.002)), 0.016)
        tg = tu
        zg = snap(rim_top + p["bail_h"] * D, 0.005)            # grip bottom
        zu0 = z_rb + 0.3 * hr
        bp.add(PartSpec("uprights", "handle", "rim", "metal",
                        {"type": "box", "size": [tu, tu, round(zg + 0.5 * tg - zu0, 4)]}, attach="sunk_in_rim",
                        pre=T(r_mid, 0, zu0), mirror_ops=["x"], world=np.eye(4)))
        bp.add(PartSpec("grip", "handle", "uprights", "metal",
                        {"type": "box", "size": [round(2 * r_mid + 1.4 * tu, 4), round(1.3 * tu, 4), tg]},
                        attach="on_uprights", world=T(0, 0, zg)))
        grip = (zg, tg, tu)
    elif p["handle"] == "ears":
        de = snap(max(0.16 * D, 6 * f), 0.005)
        te = snap(max(0.3 * de, 2.5 * f), 0.002)
        k_e = 0.55
        ear = {"type": "torus", "segments": 8, "minor_segments": 4, "thickness": torus_thickness(k_e),
               "size": [de, de, te]}
        tube = 0.5 * de * (1 - k_e)
        xe = r_out + 0.5 * de - 0.6 * tube
        bp.add(PartSpec("ears", "handle", "rim", "ear", ear, attach="sunk_in_rim_side",
                        pre=T(xe, te / 2, z_rb + 0.5 * hr) @ R(90, 0, 0), mirror_ops=["x"], world=np.eye(4)))

    if not tripod:
        return bp

    # fire logs ---------------------------------------------------------------------------------------------------
    nl = 2 * nf if (p["logs_extra"] and nf == 3) else nf
    off = 180.0 / nl if nl == nf else 30.0
    dl = snap(max(0.11 * D, 3 * f), 0.005)
    beta = p["log_tilt"]
    r_i = max(0.14 * D, 1.05 * dl / np.sin(np.pi / nl))
    z_i = (zb if style == "cyl" else _surface(prim, pot_m, r_i, nl, off)) + 0.3 * dl
    z_o = 0.5 * dl
    Ll = (z_i - z_o) / np.sin(np.radians(beta))
    lprim = {"type": "cyl", "segments": lv["log"], "size": [dl, dl, round(Ll, 4)]}
    r_o = r_i + Ll * np.cos(np.radians(beta))
    lpre = _ground(lprim, T(r_o, 0, z_o) @ R(0, -(90.0 - beta), 0))
    bp.add(PartSpec("logs", "fire_log", "pot", "wood", lprim, attach="sunk_under", pre=lpre,
                    arrays=[{"mode": "radial", "count": nl, "axis": "z", "angle": 360}], world=rz(off)))

    # chain ------------------------------------------------------------------------------------------------------
    zg, tg, tu = grip
    dp = snap(max(0.045 * D + 0.02, 2.5 * f), 0.002)
    ha = snap(2.2 * dp, 0.002)
    if budget == "tiny":
        dc = snap(max(0.5 * tu, 2.5 * f), 0.002)
        apex_bottom = snap(max(p["H"] - ha, zg + tg + 0.25), 0.005)
        z0 = zg + 0.3 * tg
        bp.add(PartSpec("chain", "chain", "grip", "metal",
                        {"type": "cyl", "segments": 4, "size": [dc, dc, round(apex_bottom + 0.4 * ha - z0, 4)]},
                        attach="sunk_both_ends", world=T(0, 0, z0)))
        chain_top = "chain"
    else:
        Lh = snap(min(max(0.16 * D, 3.3 * tu + 0.015, 0.06), 0.13), 0.002)
        Lw = snap(0.68 * Lh, 0.002)
        kk = 0.6
        t = snap(max(0.14 * Lh, 2.2 * f), 0.001)
        delta = 0.002
        pitch = kk * Lh - delta
        z1 = zg + kk * Lh / 2 - delta                          # link 1 (yz plane) round the grip
        want = max(p["H"] - ha, zg + tg + 0.25)
        nlinks = int(np.clip(round((want - z1 - 0.44 * Lh) / pitch) + 1, 2, 12))
        nb, na = (nlinks + 1) // 2, nlinks // 2
        link = {"type": "torus", "segments": lv["link"], "minor_segments": 4, "thickness": torus_thickness(kk),
                "size": [Lw, Lh, t]}
        yz = R(0, 0, 90) @ R(90, 0, 0)          # local x -> world y, y -> z, z -> x
        bp.add(_arrayed("chain_b", "chain", "grip", "metal", link, "round_grip",
                        T(-t / 2, 0, z1) @ yz, nb, 2 * pitch))
        bp.add(_arrayed("chain_a", "chain", "chain_b", "metal", link, "interlocked",
                        T(0, t / 2, z1 + pitch) @ R(90, 0, 0), na, 2 * pitch))
        z_last = z1 + (nlinks - 1) * pitch
        apex_bottom = z_last + 0.44 * Lh
        chain_top = "chain_a" if nlinks % 2 == 0 else "chain_b"

    # apex + poles -------------------------------------------------------------------------------------------------
    da = snap(max(4.4 * dp, 4 * f), 0.002)
    apex_c = apex_bottom + ha / 2
    bp.add(PartSpec("apex", "lashing", chain_top, "lash", {"type": "cyl", "segments": 8, "size": [da, da, ha]},
                    attach="on_chain_top", world=T(0, 0, round(apex_bottom, 4))))
    rho = 1.1 * dp
    z_eq = zb + 0.5 * Hp
    need = (0.5 * D * 1.12 + dp - rho) * (apex_c / max(apex_c - z_eq, 0.1)) + rho
    Rt = max(need, r_o + dl + dp, 0.6 * D * p["spread"] + 0.25)
    pole = {"type": "cyl", "segments": lv["pole"], "size": [dp, dp, 1.0]}
    zp = 0.0
    for _ in range(4):
        dx, dz = rho - Rt, apex_c - zp
        pole["size"][2] = round(float(np.hypot(dx, dz)), 4)
        pre = T(Rt, 0, zp) @ R(0, float(np.degrees(np.arctan2(dx, dz))), 0)
        low = lowest(pole, pre)
        if abs(low) < 1e-4:
            break
        zp -= low
    bp.add(PartSpec("poles", "tripod_pole", "apex", "wood", pole, attach="lashed_at_apex", pre=pre,
                    arrays=[{"mode": "radial", "count": 3, "axis": "z", "angle": 360}], world=rz(90.0)))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
