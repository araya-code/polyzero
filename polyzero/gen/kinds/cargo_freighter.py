"""cargo_freighter (scifi_vehicles): long industrial spine (open gantry truss or box keel with overhead truss
frames) carrying 2-10 cargo containers in 1 or 2 rows on cross-mounts, raised forward bridge module with glowing
viewport and comms mast, and rear engineering bay with a 2-4 engine cluster and glowing nozzles. 22-46 m long
(kept under the Judge's 50 m size cap).

Tree: spine -> truss_posts -> truss_cross -> top_rails; spine -> cargo_mounts -> containers; spine -> bridge ->
(viewport, mast); spine -> eng_bay -> engines -> nozzles -> eng_glow.

Flush rule: every truss member, mount, container, bridge, engine bay and nozzle has offset end planes so no two
parts share a coplanar same-facing surface; glow discs are smaller than their nozzle openings.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, snap
from ..parts_scifi_a import bevel, cuts, decorrelate, jitter_all, run_sampler

KIND = "cargo_freighter"
FAMILY = "scifi_vehicles"
BUDGETS = ("small", "medium")
TAGS = ("array", "open_frame", "hierarchy")

BASE = {"hull": "#9AA2AE", "frame": "#343B46", "cargo_a": "#C86428", "cargo_b": "#3B7A8C", "dark": "#232730",
        "glow": "#5EC8F2"}

LEVELS = [
    {"seg": sg, "sp_cuts": sc, "con_cuts": cc, "bev": bv, "con_bev": cb, "inset": ins, "nozzle_rec": nr}
    for sg, sc, cc, bv, cb, ins, nr in [
        (8, 0, 0, False, False, False, False),
        (8, 1, 0, True, False, False, False),
        (10, 2, 1, True, True, False, False),
        (10, 3, 1, True, True, True, False),
        (12, 4, 2, True, True, True, True),
        (12, 6, 3, True, True, True, True),
        (14, 8, 4, True, True, True, True),
        (16, 12, 5, True, True, True, True),
        (16, 16, 6, True, True, True, True),
        (16, 22, 8, True, True, True, True),
        (16, 28, 10, True, True, True, True),
    ]]
START = {"small": 2, "medium": 6}


def _params(rng, budget, preset):
    decorrelate(rng, preset)
    p = {}
    p["L"] = snap(draw(rng, preset, 34.0, 22.0, 44.0), 0.5)   # with bridge/engines stays under 50 m gate
    p["W"] = snap(p["L"] * draw(rng, preset, 0.16, 0.12, 0.22), 0.1)
    p["H"] = snap(p["L"] * draw(rng, preset, 0.15, 0.11, 0.20), 0.1)
    p["truss"] = preset != "varied" or chance(rng, 0.8)
    p["rows"] = 2 if preset == "plain" else int(rng.choice([1, 2, 2]))
    p["n_c"] = draw_int(rng, preset, 3, 2, 5)                   # per row: 2-5 (1 row) or 4-10 (2 rows)
    p["ribs"] = draw_int(rng, preset, 5, 4, 8)
    p["engines"] = draw_int(rng, preset, 4, 2, 4)
    p["eng_layout"] = "quad" if (p["engines"] == 4 and (preset == "plain" or chance(rng, 0.7))) else "row"
    p["bridge_h"] = draw(rng, preset, 1.15, 0.85, 1.55)
    p["con_fill"] = draw(rng, preset, 0.76, 0.68, 0.84)
    p["mast"] = preset == "plain" or chance(rng, 0.75)
    p["alt_cargo"] = preset != "plain" and chance(rng, 0.45)
    colours = jitter_all(rng, preset, BASE, 0.1)
    if preset != "plain" and chance(rng, 0.35):
        colours["cargo_a"], colours["cargo_b"] = colours["cargo_b"], colours["cargo_a"]
    p["colours"] = colours
    return p


def _blueprint(p, budget, lv):
    L, W, H = p["L"], p["W"], p["H"]
    diag = float(np.linalg.norm([W * 2.0, L, H * 1.8]))
    f = feature_floor(diag)
    t_min = max(0.32, snap(2.6 * f, 0.02))        # keep every structural strut/bevel above the sliver floor
    bp = Blueprint(KIND, budget, p["colours"])

    # Spine keel + bridge front + engine rear occupy [-0.46L, +0.46L] -> total length < 46 m < 50 m
    l_eng = snap(0.16 * L, 0.1)
    l_br = snap(0.16 * L, 0.1)
    l_sp = snap(0.76 * L, 0.1)
    y_sp = snap(-0.02 * L, 0.1)
    y_sp0, y_sp1 = y_sp - l_sp / 2, y_sp + l_sp / 2

    w_k = snap(max(0.45 * W, 2.5 * t_min), 0.05)
    h_k = snap(max(0.30 * H, 2.2 * t_min), 0.05)
    z_sp = 0.0

    sp_det = []
    if lv["bev"]:
        sp_det.append(bevel(max(f, snap(0.12 * min(w_k, h_k), 0.02)), 1))
    sp_det += cuts(lv["sp_cuts"], "y", 0.18, 0.82)
    bp.add(PartSpec("spine", "spine", None, "hull", {"type": "box", "size": [w_k, l_sp, h_k]},
                    attach="ground", details=sp_det, world=T(0, y_sp, z_sp)))

    # Cargo containers + cross-mounts (in 1 central row under gantry, or 2 outboard rows on flanks)
    n_c = p["n_c"]
    y_br = snap(y_sp0 + 0.45 * l_br, 0.05)
    y_eb = snap(y_sp1 - 0.1 * l_eng, 0.05)
    y_bay0 = y_br + 0.5 * l_br + 0.05 * l_sp
    y_bay1 = y_eb - 0.5 * l_eng - 0.04 * l_sp
    bay_len = y_bay1 - y_bay0
    pitch = bay_len / n_c
    c_len = snap(max(t_min * 2.2, p["con_fill"] * pitch), 0.05)

    if p["rows"] == 2:
        c_w = snap(max(0.48 * W, 2.2 * t_min), 0.05)
        c_h = snap(max(0.56 * H, 2.2 * t_min), 0.05)
        x_c = snap(0.5 * w_k + 0.5 * c_w + max(0.18 * W, 1.2 * t_min), 0.05)
        z_c = snap(z_sp + 0.12 * h_k, 0.05)
        mount_w = snap(2.0 * x_c - 0.65 * c_w, 0.05)
        mount_h = snap(max(0.24 * h_k, t_min), 0.02)
        mount_l = snap(max(0.28 * c_len, t_min), 0.02)
        y_m0 = y_bay0 + 0.5 * pitch
        bp.add(PartSpec("cargo_mounts", "mount", "spine", "frame",
                        {"type": "box", "size": [mount_w, mount_l, mount_h]},
                        attach="spine_crossbar", pre=T(0, y_m0, z_sp + 0.35 * h_k),
                        arrays=[{"mode": "linear", "count": n_c, "offset": [0.0, pitch, 0.0]}],
                        world=np.eye(4)))
        c_det = []
        if lv["con_bev"]:
            c_det.append(bevel(max(f, snap(0.08 * min(c_w, c_h), 0.02)), 1))
        if lv["inset"] and min(c_len, c_h) > 5.0 * t_min:
            c_det.append(("inset", {"faces": "side_+x", "width": round(max(t_min, 0.14 * min(c_len, c_h)), 4)}))
        c_det += cuts(lv["con_cuts"], "z", 0.22, 0.78)
        col_key = "cargo_b" if p["alt_cargo"] else "cargo_a"
        bp.add(PartSpec("containers", "cargo", "cargo_mounts", col_key,
                        {"type": "box", "size": [c_w, c_len, c_h]},
                        attach="mount_outboard", pre=T(x_c, y_m0, z_c), details=c_det,
                        arrays=[{"mode": "linear", "count": n_c, "offset": [0.0, pitch, 0.0]}],
                        world=np.eye(4), part_mirror="x"))
    else:
        c_w = snap(max(0.75 * W, 2.5 * t_min), 0.05)
        c_h = snap(max(0.55 * H, 2.2 * t_min), 0.05)
        z_c = snap(z_sp + 0.85 * h_k, 0.05)
        mount_w = snap(max(0.85 * c_w, 0.8 * w_k), 0.05)
        mount_h = snap(max(0.28 * h_k, t_min), 0.02)
        mount_l = snap(max(0.35 * c_len, t_min), 0.02)
        y_m0 = y_bay0 + 0.5 * pitch
        bp.add(PartSpec("cargo_mounts", "mount", "spine", "frame",
                        {"type": "box", "size": [mount_w, mount_l, mount_h]},
                        attach="spine_cradle", pre=T(0, y_m0, z_sp + 0.72 * h_k),
                        arrays=[{"mode": "linear", "count": n_c, "offset": [0.0, pitch, 0.0]}],
                        world=np.eye(4)))
        c_det = []
        if lv["con_bev"]:
            c_det.append(bevel(max(f, snap(0.08 * min(c_w, c_h), 0.02)), 1))
        if lv["inset"] and min(c_len, c_h) > 5.0 * t_min:
            c_det.append(("inset", {"faces": "side_+x", "width": round(max(t_min, 0.14 * min(c_len, c_h)), 4)}))
        c_det += cuts(lv["con_cuts"], "z", 0.22, 0.78)
        col_key = "cargo_b" if p["alt_cargo"] else "cargo_a"
        bp.add(PartSpec("containers", "cargo", "cargo_mounts", col_key,
                        {"type": "box", "size": [c_w, c_len, c_h]},
                        attach="cradle_top", pre=T(0, y_m0, z_c), details=c_det,
                        arrays=[{"mode": "linear", "count": n_c, "offset": [0.0, pitch, 0.0]}],
                        world=np.eye(4)))

    # Open gantry truss cage above the spine (guarantees open_frame holes in side and angled views)
    t_r = snap(max(0.07 * W, t_min), 0.02)
    w_tr = snap(c_w + 2.4 * t_r if p["rows"] == 1 else max(0.75 * w_k, 3.0 * t_r), 0.05)
    h_tr = snap((c_h + 0.9 * H) if p["rows"] == 1 else max(0.75 * H, 4.5 * t_min), 0.05)
    n_rib = p["ribs"]
    y_tr0 = y_bay0 + 0.2 * t_r
    y_tr1 = y_bay1 - 0.2 * t_r
    l_tr = y_tr1 - y_tr0
    rib_pitch = l_tr / (n_rib - 1)
    if p["truss"] and rib_pitch > 2.2 * t_r:
        z_post0 = z_sp + 0.45 * h_k
        z_top = z_sp + h_k + h_tr
        bp.add(PartSpec("truss_posts", "truss", "spine", "frame",
                        {"type": "box", "size": [t_r, t_r, z_top - z_post0]},
                        attach="spine_top_sunk", pre=T(0.5 * w_tr, y_tr0, z_post0),
                        arrays=[{"mode": "linear", "count": n_rib, "offset": [0.0, rib_pitch, 0.0]}],
                        mirror_ops=["x"], world=np.eye(4)))
        bp.add(PartSpec("truss_cross", "truss", "truss_posts", "frame",
                        {"type": "box", "size": [w_tr + 1.4 * t_r, 0.85 * t_r, t_r]},
                        attach="post_top_cap", pre=T(0, y_tr0, z_top - 0.45 * t_r),
                        arrays=[{"mode": "linear", "count": n_rib, "offset": [0.0, rib_pitch, 0.0]}],
                        world=np.eye(4)))
        bp.add(PartSpec("top_rails", "truss", "truss_cross", "hull",
                        {"type": "box", "size": [0.9 * t_r, l_tr + 1.4 * t_r, 0.9 * t_r]},
                        attach="cross_rail", pre=T(0.5 * w_tr, 0.5 * (y_tr0 + y_tr1), z_top + 0.25 * t_r),
                        mirror_ops=["x"], world=np.eye(4)))

    # Raised bridge module at the front (-Y) with viewport strip & comms mast
    w_br = snap(max(0.85 * W, 2.4 * t_min), 0.05)
    h_br = snap(max(p["bridge_h"] * H, 2.4 * t_min), 0.05)
    z_br = z_sp + 0.45 * h_k
    br_det = [("taper", {"axis": "z", "factor": 0.78})]
    if lv["bev"]:
        br_det.append(bevel(max(f, snap(0.10 * min(w_br, l_br), 0.02)), 1))
    bp.add(PartSpec("bridge", "bridge", "spine", "hull", {"type": "box", "size": [w_br, l_br, h_br]},
                    attach="bow_sunk", details=br_det, world=T(0, y_br, z_br)))

    # Glowing bridge viewport (small_colour)
    vw = snap(0.68 * w_br * 0.78, 0.05)
    vh = snap(max(0.16 * h_br, t_min), 0.02)
    vd = snap(max(0.14 * l_br, t_min), 0.02)
    bp.add(PartSpec("viewport", "window", "bridge", "glow", {"type": "box", "size": [vw, vd, vh]},
                    attach="bridge_front", world=T(0, y_br - 0.5 * l_br * 0.85 - 0.15 * vd, z_br + 0.62 * h_br)))

    if p["mast"]:
        dm = snap(max(0.08 * w_br, t_min), 0.02)
        hm = snap(max(0.45 * h_br, 2.0 * t_min), 0.05)
        bp.add(PartSpec("mast", "antenna", "bridge", "dark",
                        {"type": "cyl", "segments": 6, "size": [dm, dm, hm]},
                        attach="bridge_roof", world=T(0, y_br + 0.1 * l_br, z_br + h_br - 0.15 * h_br)))

    # Rear engineering bay & cluster of 2-4 cylindrical engines with flared nozzles and glow cores
    w_eb = snap(max(1.05 * W, 2.5 * t_min), 0.05)
    h_eb = snap(max(0.75 * H, 2.5 * t_min), 0.05)
    z_eb = snap(z_sp - 0.12 * h_eb, 0.05)
    eb_det = [("taper", {"axis": "y", "factor": 0.88})]
    if lv["bev"]:
        eb_det.append(bevel(max(f, snap(0.10 * min(w_eb, h_eb), 0.02)), 1))
    bp.add(PartSpec("eng_bay", "hull", "spine", "dark", {"type": "box", "size": [w_eb, l_eng, h_eb]},
                    attach="stern_sunk", details=eb_det, world=T(0, y_eb, z_eb)))

    ne = p["engines"]
    le = snap(max(0.08 * L, 2.2 * t_min), 0.05)
    y_e0 = y_eb + 0.5 * l_eng - 0.35 * le
    z_ec = z_eb + 0.5 * h_eb
    if p["eng_layout"] == "quad":
        de = snap(min(0.42 * w_eb, 0.44 * h_eb), 0.02)
        de = max(de, t_min * 1.6)
        dx_e = snap(0.28 * w_eb, 0.02)
        dz_e = snap(0.26 * h_eb, 0.02)
        epre = T(dx_e, y_e0, z_ec - dz_e) @ R(-90, 0, 0)
        earr = [{"mode": "linear", "count": 2, "offset": [0.0, 0.0, 2.0 * dz_e]}]
        emirr = ["x"]
    else:
        de = snap(min(0.82 * w_eb / ne, 0.65 * h_eb), 0.02)
        de = max(de, t_min * 1.6)
        epitch = (w_eb * 0.72) / max(ne - 1, 1)
        epre = T(-0.5 * epitch * (ne - 1), y_e0, z_ec) @ R(-90, 0, 0)
        earr = [{"mode": "linear", "count": ne, "offset": [epitch, 0.0, 0.0]}]
        emirr = []

    bp.add(PartSpec("engines", "engine", "eng_bay", "frame",
                    {"type": "cyl", "segments": lv["seg"], "size": [de, de, le]},
                    attach="stern_cluster", pre=epre, arrays=earr, mirror_ops=emirr, world=np.eye(4)))

    nl = snap(max(0.045 * L, 1.5 * t_min), 0.02)
    flare = 1.25
    nd = [("taper", {"axis": "z", "factor": flare})]
    if lv["nozzle_rec"] and 0.14 * de >= 1.5 * f:
        nd.append(("extrude", {"faces": "top", "distance": -round(max(f, 0.15 * nl), 4),
                               "inset": round(0.16 * de, 4)}))
    npre = T(epre[0, 3], y_e0 + 0.8 * le, epre[2, 3]) @ R(-90, 0, 0)
    bp.add(PartSpec("nozzles", "nozzle", "engines", "hull",
                    {"type": "cyl", "segments": lv["seg"], "size": [0.88 * de, 0.88 * de, nl]},
                    attach="engine_rear_sunk", pre=npre, details=nd, arrays=earr, mirror_ops=emirr, world=np.eye(4)))

    dg = snap(0.62 * 0.88 * de * flare, 0.02)
    tg = snap(max(0.36 * nl, t_min), 0.02)
    yg0 = y_e0 + 0.8 * le + (0.78 * nl if lv["nozzle_rec"] else 0.90 * nl)
    gpre = T(epre[0, 3], yg0, epre[2, 3]) @ R(-90, 0, 0)
    bp.add(PartSpec("eng_glow", "glow", "nozzles", "glow",
                    {"type": "cyl", "segments": lv["seg"], "size": [dg, dg, tg]},
                    attach="nozzle_core", pre=gpre, arrays=earr, mirror_ops=emirr, world=np.eye(4)))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    return run_sampler(lambda _: _params(rng, budget, preset), _blueprint, budget, LEVELS, START[budget], cfg)
