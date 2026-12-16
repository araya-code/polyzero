"""starfighter (scifi_vehicles): a round fuselage (cylinder along the length) with a cone nose, a glass canopy,
rib rings (linear array), swept and / or dihedral wings (a part-level mirror pair, thin and tapered, 2 or 4 wings at
up to 60 degrees) carrying trailing-edge flaps (linear array) and wingtip guns, 1-4 engines at the tail (single, or a
radial array of 2-4 around the fuselage axis) with flared nozzles and glow discs, and a V-tail / twin / dorsal fin
(canted fins are tilted). 6-20 m long.

Tree: fuselage -> nose, canopy, rings, wing_a -> (flaps_a, gun_a), wing_b -> (gun_b), engines -> nozzles -> glow,
tail (mirror-op pair).

Flush rule: canopy, rings, engines and fins are sunk into the fuselage with their own planes off its planes, the nose
stacks on the fuselage front (touching discs face opposite ways), flaps are thinner than the wing they overlap, glow
discs are smaller than their nozzles.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, apothem, chance, draw, draw_int, feature_floor, snap
from ..parts_scifi_a import cuts, decorrelate, jitter_all, run_sampler

KIND = "starfighter"
FAMILY = "scifi_vehicles"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "thin", "hierarchy")

BASE = {"hull": "#B9C0CC", "accent": "#C0392B", "dark": "#3A3F4B", "glass": "#4FB3E8", "glow": "#7FDBFF",
        "metal": "#8A8F98"}

LEVELS = [
    {"seg": sg, "fcuts": fc, "ncuts": nc, "rings": rg, "flaps": fl, "wcuts": wc, "gun_seg": gs, "cano": cs,
     "eng_seg": es, "wribs": wr}
    for sg, fc, nc, rg, fl, wc, gs, cs, es, wr in [
        (8, 0, 0, 0, 3, 0, 6, 6, 8, 0),
        (8, 0, 0, 2, 4, 0, 6, 8, 8, 0),
        (8, 1, 0, 3, 5, 0, 6, 8, 8, 0),
        (12, 1, 0, 4, 6, 1, 8, 8, 10, 0),
        (12, 2, 1, 6, 8, 1, 8, 10, 12, 0),
        (12, 3, 1, 8, 10, 2, 8, 10, 12, 0),
        (16, 3, 2, 10, 12, 3, 8, 12, 12, 2),
        (16, 5, 2, 12, 16, 4, 10, 12, 16, 4),
        (16, 8, 3, 16, 20, 6, 10, 14, 16, 6),
        (16, 12, 4, 20, 26, 8, 12, 16, 16, 8),
        (16, 16, 5, 24, 30, 10, 12, 16, 16, 10),
        (16, 20, 6, 28, 32, 12, 12, 16, 16, 14),
        (16, 24, 8, 32, 32, 16, 12, 16, 16, 18),
        (16, 26, 10, 32, 32, 20, 12, 16, 16, 24),
        (16, 26, 12, 32, 32, 24, 12, 16, 16, 32),
    ]]
START = {"small": 3, "medium": 8}


def _params(rng, budget, preset):
    decorrelate(rng, preset)
    p = {}
    p["L"] = snap(draw(rng, preset, 12.0, 6.0, 20.0), 0.05)
    p["Df"] = snap(p["L"] * draw(rng, preset, 0.13, 0.095, 0.17), 0.01)        # fuselage diameter
    p["Lb"] = draw(rng, preset, 0.6, 0.5, 0.68)                                  # body length / L
    p["nose"] = draw(rng, preset, 0.27, 0.18, 0.34)                              # nose cone length / L
    mode = "swept" if preset == "plain" else str(rng.choice(["swept", "dihedral", "both"]))
    if preset == "hard" and chance(rng, 0.85):
        mode = str(rng.choice(["dihedral", "both"]))
    p["sweep"] = snap(float(rng.uniform(15.0, 55.0)) if mode != "dihedral" else float(rng.uniform(0.0, 25.0)), 2.5)
    p["dih"] = snap(float(rng.uniform(15.0, 60.0)), 2.5) if mode != "swept" else float(rng.choice([0.0, 0.0, 5.0]))
    if preset == "plain":
        p["sweep"], p["dih"] = 30.0, 0.0
    p["span"] = draw(rng, preset, 0.4, 0.26, 0.56)                               # per wing, x L
    p["chord"] = draw(rng, preset, 0.2, 0.12, 0.28)                              # x L
    p["thick"] = draw(rng, preset, 0.02 if preset != "hard" else 0.014, 0.011, 0.03 if preset != "hard" else 0.02)
    p["wtaper"] = draw(rng, preset, 0.55, 0.35, 0.8)
    p["wing_z"] = draw(rng, preset, -0.1, -0.45, 0.25)                           # x fuselage radius
    p["wing_y"] = draw(rng, preset, 0.5, 0.4, 0.62)                              # along the body from the front
    p["wings4"] = preset != "plain" and chance(rng, 0.35)
    p["guns"] = preset == "plain" or chance(rng, 0.8)
    p["gun_n"] = draw_int(rng, preset, 1, 1, 2)
    p["engines"] = draw_int(rng, preset, 2, 1, 4)
    p["eng_r"] = draw(rng, preset, 0.34, 0.28, 0.42)                             # nacelle radius / fuselage radius
    p["tail"] = "vtail" if preset == "plain" else str(rng.choice(["vtail", "twin", "dorsal", "vtail"]))
    p["tail_cant"] = snap(float(rng.uniform(15.0, 40.0)), 2.5) if p["tail"] == "vtail" else 0.0
    if preset == "plain":
        p["tail_cant"] = 25.0
    p["tail_h"] = draw(rng, preset, 0.12, 0.08, 0.18)                            # x L
    p["tail_c"] = draw(rng, preset, 0.14, 0.09, 0.2)                             # x L
    p["rings_on"] = preset == "plain" or chance(rng, 0.7)
    colours = jitter_all(rng, preset, BASE, 0.1)
    if preset != "plain" and chance(rng, 0.3):
        colours["hull"], colours["metal"] = colours["metal"], colours["hull"]
    p["colours"] = colours
    return p


def _blueprint(p, budget, lv):
    L, Df, seg = p["L"], p["Df"], lv["seg"]
    diag = float(np.linalg.norm([L, 2 * p["span"] * L, Df]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])
    Lb = snap(p["Lb"] * L, 0.01)
    ln = snap(p["nose"] * L, 0.01)
    y_r = L / 2 - 0.07 * L                             # fuselage rear face
    zc = 0.0                                           # fuselage axis (the ground snap lifts the model)
    Rb = Df / 2
    ap = apothem(Rb, seg)

    # fuselage: cylinder lying along y (local +z = world -y), rear face at y_r
    fus = [] + cuts(lv["fcuts"], "z")
    bp.add(PartSpec("fuselage", "fuselage", None, "hull", {"type": "cyl", "segments": seg, "size": [Df, Df, Lb]},
                    attach="ground", details=fus, world=T(0, y_r, zc) @ R(90, 0, 0)))
    y_f = y_r - Lb                                     # fuselage front face
    nd = [] + cuts(lv["ncuts"], "z")
    bp.add(PartSpec("nose", "nose_cone", "fuselage", "accent", {"type": "cone", "segments": seg, "size": [Df, Df, ln]},
                    attach="stack_front", details=nd, world=T(0, y_f, zc) @ R(90, 0, 0)))

    # canopy: flattened glass bubble on the top of the body, forward half
    cl = snap(0.2 * L, 0.01)
    cw = snap(0.62 * Df, 0.01)
    ch = snap(0.5 * Df, 0.01)
    cy = y_r - 0.72 * Lb
    bp.add(PartSpec("canopy", "canopy", "fuselage", "glass",
                    {"type": "uvsphere", "segments": lv["cano"], "rings": max(3, lv["cano"] // 2),
                     "size": [cw, cl, ch * 1.6]}, attach="top_sunk", world=T(0, cy, zc + ap - 0.45 * ch)))

    # wings: thin tapered boxes, swept (rotate about z) and canted (rotate about y); a mirror pair with children
    span, chord, thick = snap(p["span"] * L, 0.01), snap(p["chord"] * L, 0.01), snap(p["thick"] * L, 0.005)
    thick = max(thick, 3 * f)
    tf = p["wtaper"]
    yw = y_r - p["wing_y"] * Lb
    pairs = [("wing_a", p["dih"], p["wing_z"])]
    if p["wings4"]:
        pairs.append(("wing_b", -max(p["dih"], 20.0), p["wing_z"] - 0.5 if p["dih"] < 20 else p["wing_z"]))
    for k, (name, dih, wz) in enumerate(pairs):
        sweep = p["sweep"]
        frame = T(0.4 * ap, yw + (0.0 if k == 0 else 0.12 * chord), zc + wz * ap) @ R(0, -dih, sweep)
        wd = [("taper", {"axis": "x", "factor": round(tf, 4)})] + cuts(lv["wcuts"], "x")
        bp.add(PartSpec(name, "wing", "fuselage", "hull" if k == 0 else "metal",
                        {"type": "box", "size": [span, chord, thick]}, attach="side_sunk", details=wd,
                        world=frame @ T(span / 2, 0, -thick / 2), part_mirror="x"))
        tip = frame @ np.array([span, 0.0, 0.0, 1.0])
        cs, ss = np.cos(np.radians(sweep)) * np.cos(np.radians(dih)), np.sin(np.radians(sweep))

        def clear(y_edge, cs=cs, ss=ss):
            """Wing-frame x from which a point at chordwise offset y_edge is outside the fuselage."""
            return max(0.1 * span, (1.15 * Rb - 0.4 * ap + ss * y_edge) / cs)

        # the wingtip guns swallow the outer end of the wing: flaps and ribs stop before them (else one copy is hidden)
        dg = snap(max(0.03 * L, 2.2 * thick), 0.005)
        wx, wy, wz_dir = frame[:3, 0]
        step = 1.7 * dg / float(np.hypot(wx, wz_dir))            # second barrel: 1.7 diameters further in along the wing
        x_end = span
        if k == 0 and p["guns"]:
            x_end = span - 1.2 * dg / cs - (step if p["gun_n"] == 2 else 0.0) - f

        if k == 0 and lv["flaps"]:
            xs = clear(0.5 * chord + 0.3 * chord)                # start outside the fuselage (sweep swings the edge in)
            room = min(0.97 * span, x_end) - xs
            nfl = max(1, min(lv["flaps"], int(room / (2.4 * f))))
            pitch = room / nfl
            fw = max(f, snap(0.55 * pitch, 0.005))
            fd = snap(0.3 * chord, 0.005)
            fh = max(f, snap(0.5 * thick * tf, 0.005))
            if pitch > fw + f and fh < thick * tf * 0.9:
                dy = chord * (tf - 1.0) / 2 * pitch / span
                y0 = chord * (1.0 + (tf - 1.0) * (xs + 0.5 * pitch) / span) / 2 + 0.1 * fd
                bp.add(PartSpec("flaps_a", "flap", name, "dark", {"type": "box", "size": [fw, fd, fh]},
                                attach="trailing_edge_sunk", pre=T(xs + 0.5 * pitch, y0, -fh / 2),
                                arrays=[{"mode": "linear", "count": nfl, "offset": [pitch, dy, 0.0]}], world=frame))
        if k == 0 and lv["wribs"]:
            xs = clear(0.5 * chord * tf)
            room = min(0.9 * span, x_end) - xs
            nr = max(1, min(lv["wribs"], int(room / (2.4 * f))))
            pitch = room / nr
            rw = max(f, snap(0.45 * pitch, 0.005))
            rl = snap(0.55 * chord * tf, 0.01)
            rh = max(f, snap(0.5 * thick * tf, 0.005))
            if pitch > rw + f:
                dz = thick / 2 * (tf - 1.0) * pitch / span
                x0 = xs + 0.5 * pitch
                ztop = thick / 2 * (1.0 + (tf - 1.0) * x0 / span)
                bp.add(PartSpec("wing_ribs", "rib", name, "accent", {"type": "box", "size": [rw, rl, rh]},
                                attach="wing_top_sunk", pre=T(x0, 0.0, ztop - 0.35 * rh),
                                arrays=[{"mode": "linear", "count": nr, "offset": [pitch, 0.0, dz]}], world=frame))
        if k == 0 and p["guns"]:
            lg = snap(0.15 * L, 0.01)
            n = p["gun_n"]
            gd = [{"mode": "linear", "count": 2, "offset": [-step * wx, -step * wz_dir, step * wy]}] if n == 2 else []
            bp.add(PartSpec("gun_a", "gun", name, "metal", {"type": "cyl", "segments": lv["gun_seg"], "size": [dg, dg, lg]},
                            attach="wingtip_sunk", pre=T(0, 0, 0) if gd else None, arrays=gd,
                            world=T(tip[0] - 0.7 * dg, tip[1] + 0.35 * chord * tf, tip[2]) @ R(90, 0, 0),
                            part_mirror="none"))

    # fuselage rib rings behind the wings (linear array along the length)
    if p["rings_on"] and lv["rings"]:
        rd = snap(1.07 * Df, 0.01)
        room = (y_r - 0.05 * Lb) - (yw + 0.6 * chord + 0.04 * L)
        nr = min(lv["rings"], 32)
        if room > 0.05 * L and nr:
            pitch = room / nr
            rh = max(f, snap(0.4 * pitch, 0.005))
            if pitch > rh + f:
                bp.add(PartSpec("rings", "rib", "fuselage", "dark", {"type": "cyl", "segments": seg, "size": [rd, rd, rh]},
                                attach="wrap_body",
                                pre=T(0, 0, 0.5 * (pitch - rh)), arrays=[{"mode": "linear", "count": nr, "offset": [0.0, 0.0, pitch]}],
                                world=T(0, y_r - 0.05 * Lb, zc) @ R(90, 0, 0)))

    # engines: nacelles at the tail, a radial array around the fuselage axis (or one central), with nozzles and glow
    n = p["engines"]
    re = snap(p["eng_r"] * Rb, 0.005)
    le = snap(0.3 * L, 0.01)
    y_e = y_r + 0.06 * L                               # nacelle rear end
    rr = 0.0 if n == 1 else snap(0.9 * Rb, 0.01)
    if n == 1:
        re = snap(max(re, 0.5 * Rb), 0.005)
    a0 = 90.0 if n in (2, 3) else 45.0                 # first nacelle: n = 2 sideways, 3 on top, 4 diagonal
    if n == 2:
        a0 = 0.0
    pre = T(0, 0, 0) @ R(0, 0, a0) @ T(rr, 0, 0)
    arr = [{"mode": "radial", "count": n, "axis": "z", "angle": 360}] if n > 1 else []
    bp.add(PartSpec("engines", "engine", "fuselage", "metal",
                    {"type": "cyl", "segments": lv["eng_seg"], "size": [2 * re, 2 * re, le]},
                    attach="tail_sunk", pre=pre if arr else None, arrays=arr,
                    world=T(0, y_e, zc) @ R(90, 0, 0)))
    nl = snap(0.1 * L, 0.01)
    flare = 1.3
    bp.add(PartSpec("nozzles", "nozzle", "engines", "dark",
                    {"type": "cyl", "segments": lv["eng_seg"], "size": [2 * re * 0.92, 2 * re * 0.92, nl]},
                    attach="engine_rear_sunk", pre=pre if arr else None, arrays=arr,
                    details=[("taper", {"axis": "z", "factor": flare})],
                    world=T(0, y_e - 0.1 * nl, zc) @ R(-90, 0, 0)))
    tg = max(3 * f, snap(0.025 * L, 0.005))
    gl = snap(0.8 * 2 * re * 0.92 * flare, 0.005)
    bp.add(PartSpec("glow", "glow", "nozzles", "glow", {"type": "cyl", "segments": lv["eng_seg"], "size": [gl, gl, tg]},
                    attach="nozzle_rear_sunk", pre=pre if arr else None, arrays=arr,
                    world=T(0, y_e - 0.1 * nl + nl - 0.5 * tg, zc) @ R(-90, 0, 0)))

    # tail fins: V-tail (canted, tilted), twin vertical or one dorsal fin
    th, tc = snap(p["tail_h"] * L, 0.01), snap(p["tail_c"] * L, 0.01)
    tt = max(snap(0.012 * L, 0.005), 3 * f)
    ty = y_r - 0.5 * tc + 0.02 * L
    if p["tail"] == "dorsal":
        bp.add(PartSpec("tail", "tail_fin", "fuselage", "accent", {"type": "box", "size": [tt, tc, th + 0.3 * Rb]},
                        attach="top_sunk", world=T(0, ty, zc + ap - 0.3 * Rb)))
    else:
        cant = p["tail_cant"]
        x0 = 0.55 * ap if p["tail"] == "vtail" else 0.8 * ap
        bp.add(PartSpec("tail", "tail_fin", "fuselage", "accent", {"type": "box", "size": [tt, tc, th + 0.3 * Rb]},
                        attach="top_sunk", pre=T(x0, ty, zc + 0.55 * ap) @ R(0, cant, 0), mirror_ops=["x"],
                        world=np.eye(4)))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    return run_sampler(lambda _: _params(rng, budget, preset), _blueprint, budget, LEVELS, START[budget], cfg)
