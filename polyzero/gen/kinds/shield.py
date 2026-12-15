"""shield (medieval_fantasy): a board standing upright on its lower edge, front facing -y, 0.5-1.2 m tall.
Three outlines:
  round  - a disc (cyl, flats at top/bottom/sides) with a raised torus rim straddling its edge, rivets in a radial
           ring on the rim's flat front ring;
  heater - a straight upper board and a pyramid point (4-segment cone, base = the board's bottom face), the
           outline wrapped by raised rim bars (top bar, side bars and point bars by mirror ops; the point bars are
           cut and mirrored at x = 0, so the V is one shell), rivets in rows on the side bars;
  kite   - a half-disc top, a short straight board and a long point, rim bars on the sides and the point, rivets
           in rows along the point bars.
Central boss (dome, cone or stepped), optional spike, optional cross band (vertical + horizontal straps).

Tree: board -> rim -> rivets; board -> boss -> spike; board -> band_v, band_h;
      board -> board_point -> point_bars (-> rivets); board -> side_bars (-> rivets), top_bar, top_disc.
Flush rule: every raised piece has its own proud height (rim bars h1/h2/h3, straps below them, the horizontal
strap below the vertical one); strap and bar ends stop inside the bars or the rim, never in a board plane.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, feature_floor, fit_budget, snap
from ..parts_medieval_a import apart, cuts, palette

KIND = "shield"
FAMILY = "medieval_fantasy"
BUDGETS = ("tiny", "small")
TAGS = ("array", "hierarchy")

BASE = {"paint": "#B23A3A", "metal": "#8A8F98", "boss": "#D9A93B", "rivet": "#3A3F4B", "band": "#8A8F98",
        "paint2": "#EDE6D6", "gold": "#E8C547"}
PAINTS = ("#B23A3A", "#2F5D9B", "#2E6B3A", "#E3B23C", "#EDE6D6", "#8B5E3C", "#5B3A75")
METALS = ("#8A8F98", "#3A3F4B", "#B08D57", "#A7ADB5")

LEVELS = [
    {"boss": (8, 4), "rivet_seg": 6, "bar_bevel": 0, "cuts": 0, "spike_seg": 4, "bar_cuts": 0},
    {"boss": (8, 4), "rivet_seg": 6, "bar_bevel": 0, "cuts": 1, "spike_seg": 6, "bar_cuts": 0},
    {"boss": (10, 5), "rivet_seg": 6, "bar_bevel": 1, "cuts": 1, "spike_seg": 6, "bar_cuts": 1},
    {"boss": (12, 6), "rivet_seg": 8, "bar_bevel": 1, "cuts": 2, "spike_seg": 8, "bar_cuts": 2},
    {"boss": (12, 6), "rivet_seg": 8, "bar_bevel": 1, "cuts": 3, "spike_seg": 8, "bar_cuts": 3},
    {"boss": (16, 8), "rivet_seg": 10, "bar_bevel": 2, "cuts": 4, "spike_seg": 12, "bar_cuts": 5},
    {"boss": (16, 8), "rivet_seg": 12, "bar_bevel": 2, "cuts": 6, "spike_seg": 16, "bar_cuts": 8},
]
START = {"tiny": 1, "small": 3}


def _params(rng, budget, preset):
    p = {}
    p["shape"] = str(rng.choice(["round", "heater", "kite"], p=[0.4, 0.35, 0.25]))
    p["H"] = snap(draw(rng, preset, 0.8, 0.5, 1.2))
    p["t"] = snap(p["H"] * draw(rng, preset, 0.05, 0.04, 0.065), 0.005, low=0.02)
    if p["shape"] == "round":
        p["W"] = p["H"]
        n_opts = (8, 12) if budget == "tiny" else (12, 16)
        p["n"] = n_opts[1] if preset == "plain" else int(rng.choice(n_opts))
        k_opts = [k for k in (4, 6, 8, 12, 16) if p["n"] % k == 0 and k >= p["n"] // 2]
        p["k"] = k_opts[-1] if preset == "plain" else int(rng.choice(k_opts))
    elif p["shape"] == "heater":
        p["W"] = snap(p["H"] * draw(rng, preset, 0.72, 0.62, 0.82))
        p["Hu"] = snap(p["H"] * draw(rng, preset, 0.55, 0.45, 0.62))
    else:
        p["W"] = snap(p["H"] * draw(rng, preset, 0.55, 0.48, 0.62))
        p["Hu"] = snap(p["W"] * draw(rng, preset, 0.6, 0.55, 0.75))
    p["rw"] = snap(p["W"] * draw(rng, preset, 0.075, 0.06, 0.1), 0.005, low=0.025)
    p["h"] = snap(p["t"] * draw(rng, preset, 0.45, 0.35, 0.6), 0.001, low=0.008)
    p["boss_d"] = draw(rng, preset, 0.26, 0.18, 0.32)
    p["boss_style"] = "dome" if preset == "plain" else str(rng.choice(["dome", "cone", "stepped"]))
    p["spike"] = preset != "plain" and chance(rng, 0.35 if preset == "varied" else 0.5)
    p["band"] = preset != "plain" and p["shape"] != "kite" and chance(rng, 0.45)
    p["rows"] = 4 if preset == "plain" else int(rng.integers(3, 6))
    p["rivets"] = True if preset == "plain" else chance(rng, 0.85 if preset == "varied" else 0.9)
    c = palette(rng, BASE, preset)
    if preset != "plain":
        c["paint"] = palette(rng, {"p": str(rng.choice(PAINTS))}, preset, 0.08)["p"]
        c["metal"] = palette(rng, {"m": str(rng.choice(METALS))}, preset, 0.08)["m"]
        c["band"] = c["metal"] if chance(rng, 0.5) else c["paint2"]
        if c["band"] == c["paint"]:
            c["band"] = c["metal"]
    if preset == "plain" or (preset == "varied" and chance(rng, 0.5)):
        c["rivet"] = c["metal"]
    if preset == "hard" and chance(rng, 0.85):  # rivets in a colour of their own (a small-colour part)
        p["rivets"] = True
        c["rivet"] = palette(rng, {"g": BASE["gold"]}, preset, 0.08)["g"]
        if c["boss"] == c["rivet"]:
            c["boss"] = c["metal"]
    if c["boss"] == c["paint"]:
        c["boss"] = BASE["boss"]
    p["colours"] = c
    return p


def _boss(bp, p, lv, f, centre_z, y_front, size_cap):
    """Boss on the board's front face (y_front) at height centre_z; spike on it."""
    b = snap(min(p["boss_d"] * p["W"], size_cap), 0.005, low=4 * f)
    t = p["t"]
    style = p["boss_style"]
    if style == "dome":
        bz = snap(0.6 * b, 0.005, low=3 * f)
        sink = min(0.4 * bz, 0.6 * t)
        seg, rings = lv["boss"]
        prim = {"type": "uvsphere", "segments": seg, "rings": rings, "size": [b, b, bz]}
        details = []
    elif style == "cone":
        bz = snap(0.45 * b, 0.005, low=3 * f)
        sink = min(0.25 * bz, 0.5 * t)
        prim = {"type": "cone", "segments": lv["boss"][0], "size": [b, b, bz]}
        details = cuts("z", min(lv["cuts"], 2), 0.0, 0.6)
    else:
        bz = snap(0.35 * b, 0.005, low=3 * f)
        sink = min(0.3 * bz, 0.5 * t)
        prim = {"type": "cyl", "segments": lv["boss"][0], "size": [b, b, bz]}
        details = [("extrude", {"faces": "top", "distance": round(0.5 * bz, 4), "inset": round(0.25 * b, 4)})]
        if lv["bar_bevel"]:
            details.append(("bevel", {"edges": "top_ring", "width": round(max(f, 0.06 * b), 4), "segments": 1}))
    sink = apart(sink, [max(f, 0.004), max(f, 0.004) + max(0.003, f)], max(0.003, f))
    y0 = y_front + sink
    depths, flats = [], []            # front-plane depths (from the board face) and x/z flat offsets of the boss
    if style == "stepped":
        depths = [bz - sink, 1.5 * bz - sink]
        cs = float(np.cos(np.pi / lv["boss"][0]))
        flats = [0.5 * b, 0.5 * b * cs, 0.25 * b, 0.25 * b * cs]
    bp.add(PartSpec("boss", "boss", "board", "boss", prim, attach="front_face_sunk", details=details,
                    world=T(0, y0, centre_z) @ R(90, 0, 0)))
    top = y0 - bz - (0.5 * bz if style == "stepped" else 0.0)
    if p["spike"]:
        sd = snap(0.28 * b, 0.005, low=3 * f)
        sh = snap(0.55 * b, 0.005)
        bp.add(PartSpec("spike", "boss_spike", "boss", "boss",
                        {"type": "cone", "segments": lv["spike_seg"], "size": [sd, sd, sh]},
                        attach="boss_top_sunk", world=T(0, top + 0.2 * sh + 0.06 * bz, centre_z) @ R(90, 0, 0)))
    return depths, flats


SG = 0.003      # plane separation for straps, rivets and boss flats (3x the 1 mm flush distance)


def _clear(values, planes, gap):
    """True when every value is at least `gap` from every plane."""
    return all(abs(v - q) >= gap for v in values for q in planes)


def _band_width(bw, f, flats):
    """Strap width: grown in 2 mm steps until the vertical strap's side planes (+-bw/2) and the horizontal strap's
    lower plane (0.9 bw below the boss axis) are clear of every vertical/horizontal flat of the boss."""
    for _ in range(200):
        if _clear([0.5 * bw, 0.9 * bw], flats, SG):
            break
        bw += 0.002
    return round(bw, 4)


def _nearest(target, others, gap, step=0.0005):
    """The value closest to `target` (ties go up) that is at least `gap` from every value in `others` and at
    least `gap` above the board face (depth 0): a proud height that avoids every other front plane."""
    for i in range(400):
        for v in (target + i * step, target - i * step):
            if v >= gap and all(abs(v - o) >= gap for o in others):
                return v
    raise ValueError("no clear depth")


def _band_proud(base, v_avoid, h_avoid, f):
    """Proud heights (vertical, horizontal strap): each at least a gap from the front planes of the parts it
    crosses (`v_avoid`, `h_avoid`) and from the other strap; the horizontal strap is aimed one SG below the
    vertical one (the boss then stays visible above both)."""
    pv = _nearest(base, v_avoid, SG)
    ph = _nearest(pv - SG, h_avoid + [pv], SG)
    return round(pv, 4), round(ph, 4)


def _strap(bp, name, parent, size, y_back, proud, f, centre, extra_sink=0.0):
    """A strap (band) on the board front: back sunk into the board, `proud` in front of it."""
    sx, sz = size
    sink = max(f, 0.004) + extra_sink
    bp.add(PartSpec(name, "band", parent, "band", {"type": "box", "size": [sx, proud + sink, sz]},
                    attach="front_face_sunk", world=T(centre[0], y_back + sink - (proud + sink) / 2, centre[1])))


def _round(p, budget, lv):
    D, t, n, rw, h = p["W"], p["t"], p["n"], p["rw"], p["h"]
    f = feature_floor(float(np.linalg.norm([D, D, t + 2 * h])))
    bp = Blueprint(KIND, budget, p["colours"])
    zc = D / 2
    a = D / 2                               # board apothem (n % 4 == 0: flats face +-x and +-z)
    bd = cuts("z", lv["cuts"]) if budget != "tiny" else []
    bp.add(PartSpec("board", "board", None, "paint", {"type": "cyl", "segments": n, "size": [D, D, t]},
                    attach="ground_edge", details=bd, world=T(0, t / 2, zc) @ R(90, 0, 0)))
    # rim: torus straddling the edge, tube radial width rw at the flats, outer flats at a + 0.45 rw
    do = snap(2 * (a + 0.45 * rw), 0.005)
    q = rw / do
    r = 0.5 * q / (0.707 + 0.293 * q)
    th = t + 2 * h
    bp.add(PartSpec("rim", "rim", "board", "metal",
                    {"type": "torus", "segments": n, "minor_segments": 4, "thickness": round(2 * r, 4),
                     "size": [do, do, th]}, attach="edge_wrap", world=T(0, th / 2, zc) @ R(90, 0, 0)))
    ro = do / 2                              # rim outer flat; inner flat = ro - rw
    gap = max(0.003, 1.5 * f)
    depths = [h]
    if p["rivets"]:
        rr = snap(min(0.3 * rw, 0.022), 0.001, low=max(0.006, 1.5 * f))
        rh = snap(max(0.5 * rr, 1.5 * f, SG + 0.001), 0.001)
        sink = round(0.35 * rh, 4)
        rc = ro - rw / 2
        depths.append(h + rh)
        # half-step turn so that no rivet sits on the vertical / horizontal axis (where the straps run)
        k = p["k"]
        best = max(range(0, 360 // k * 2), key=lambda i: min(
            min((i * 0.5 + j * 360.0 / k) % 90.0, 90.0 - (i * 0.5 + j * 360.0 / k) % 90.0) for j in range(k)))
        turn = best * 0.5
        bp.add(PartSpec("rivets", "rivet", "rim", "rivet",
                        {"type": "cyl", "segments": lv["rivet_seg"], "size": [2 * rr, 2 * rr, rh + sink]},
                        attach="rim_front_face", pre=R(0, turn, 0) @ T(rc, -th / 2 + sink, 0) @ R(90, 0, 0),
                        arrays=[{"mode": "radial", "count": p["k"], "axis": "y", "angle": 360}],
                        world=T(0, 0, zc)))
    bd_, bf_ = _boss(bp, p, lv, f, zc, -t / 2, 0.36 * D)
    if p["band"]:
        bw = snap(0.12 * D, 0.005, low=3 * f)
        bw = _band_width(bw, f, bf_)
        pv, ph = _band_proud(max(0.55 * h, 2 * f), [h] + bd_, [h] + bd_, f)
        end = a + 0.2 * rw
        _strap(bp, "band_v", "board", (bw, 2 * end), -t / 2, pv, f, (0.0, zc - end))
        _strap(bp, "band_h", "board", (2 * end, round(0.9 * bw, 4)), -t / 2, ph, f, (0.0, zc - 0.45 * bw),
               max(0.003, f))
    return bp


def _pointed(p, budget, lv):
    W, t, Hu, rw, h, H = p["W"], p["t"], p["Hu"], p["rw"], p["h"], p["H"]
    kite = p["shape"] == "kite"
    L = snap(H - Hu - (W / 2 if kite else 0.0), 0.01, low=0.3 * W)
    f = feature_floor(float(np.linalg.norm([W + rw, t + 2 * h, L + Hu + W / 2])))
    bp = Blueprint(KIND, budget, p["colours"])
    Hp = L
    # three proud heights for the three bar families (top / sides / point), 3+ mm apart
    gap = max(0.003, 1.5 * f)
    h1, h2, h3 = h, h + gap, h + 2 * gap
    bd = cuts("x", lv["cuts"]) if budget != "tiny" else []
    bp.add(PartSpec("board", "board", None, "paint", {"type": "box", "size": [W, t, Hu]}, attach="ground_point",
                    details=bd, world=T(0, 0, Hp)))
    bp.add(PartSpec("board_point", "board", "board", "paint", {"type": "cone", "segments": 4, "size": [W, t, L]},
                    attach="bottom_face", world=T(0, 0, Hp) @ R(180, 0, 0)))
    bev = [("bevel", {"edges": "all", "width": round(max(f, 0.12 * rw), 4), "segments": lv["bar_bevel"]})] \
        if lv["bar_bevel"] and 0.24 * rw >= 2.5 * f else []
    if kite:
        n_top = 8 if budget == "tiny" else 8 + 4 * min(lv["cuts"], 2)
        bp.add(PartSpec("top_disc", "board", "board", "paint",
                        {"type": "cyl", "segments": n_top, "size": [W - 2 * gap, W - 2 * gap, t - 2 * gap]},
                        attach="top_edge_sunk", world=T(0, (t - 2 * gap) / 2, Hp + Hu) @ R(90, 0, 0)))
        has_rim = (4 + int(p["spike"]) + 3 + n_top // 2) <= (12 if budget == "tiny" else 24)
        tan_half = float(np.tan(np.pi / n_top))
        side_top = Hp + Hu + (W / 2 + rw / 2) * tan_half
    else:
        n_top = 0
        has_rim = True
        rw1 = snap(1.05 * rw, 0.005)
        bp.add(PartSpec("top_bar", "rim", "board", "metal", {"type": "box", "size": [W + 0.5 * rw, t + 2 * h1, rw1]},
                        attach="edge_wrap", details=list(bev), world=T(0, 0, Hp + Hu - rw1 / 2)))
        # side bar tops: a fraction of the way from the board top B to the top bar's top T, such that the flat top
        # and the bevel planes (which depend on T - top and the h1/h2 step) clear those of the top bar and board
        frac = next((c for c in (0.5, 0.4, 0.6, 0.3, 0.7)
                     if rw1 / 2 * c >= 0.002 and rw1 / 2 * (1 - c) >= 0.002
                     and abs(rw1 / 2 * (1 - c) - gap) >= 0.002), 0.5)
        side_top = Hp + Hu + rw1 / 2 * frac
    phi = float(np.degrees(np.arctan2(W / 2, L)))
    d = np.array([np.sin(np.radians(phi)), 0.0, np.cos(np.radians(phi))])
    if has_rim:
        z0 = Hp - 0.5 * rw
        bp.add(PartSpec("side_bars", "rim", "board", "metal", {"type": "box", "size": [rw, t + 2 * h2, side_top - z0]},
                        attach="edge_wrap", pre=T(W / 2, 0, z0), details=bev + cuts("z", lv["bar_cuts"]), mirror_ops=["x"],
                        world=np.eye(4)))
        e0, e1 = rw, 0.5 * rw
        Lb = float(np.hypot(W / 2, L)) + e0 + e1
        start = -e0 * d                                     # the tip is at the origin
        bp.add(PartSpec("point_bars", "rim", "board_point", "metal", {"type": "box", "size": [rw, t + 2 * h3, Lb]},
                        attach="edge_wrap", pre=T(*start) @ R(0, phi, 0), details=bev + cuts("z", lv["bar_cuts"]), mirror_ops=["x"],
                        world=np.eye(4)))
        if kite:
            L_arch = (W + rw) * tan_half
            for k in range(1, n_top // 4):
                theta = k * (2 * np.pi / n_top)
                theta_deg = k * 360.0 / n_top
                hk = h1 if k % 2 == 1 else h2
                t_vec = np.array([-np.sin(theta), 0.0, np.cos(theta)])
                mid = np.array([W / 2 * np.cos(theta), 0.0, Hp + Hu + W / 2 * np.sin(theta)])
                p0 = mid - (L_arch / 2) * t_vec
                bp.add(PartSpec(f"arch_bars_{k}", "rim", "top_disc", "metal",
                                {"type": "box", "size": [rw, t + 2 * hk, L_arch]},
                                attach="edge_wrap", pre=T(*p0) @ R(0, -theta_deg, 0), details=list(bev),
                                mirror_ops=["x"], world=np.eye(4)))
            h_top = h1 if (n_top // 4) % 2 == 1 else h2
            bp.add(PartSpec("top_bar", "rim", "top_disc", "metal",
                            {"type": "box", "size": [L_arch, t + 2 * h_top, rw]},
                            attach="edge_wrap", details=list(bev),
                            world=T(0, 0, Hp + Hu + W / 2 - rw / 2)))
    depths = ([h1, h2, h3] if has_rim else []) if (not kite or has_rim) else []
    zb = Hp + (0.5 * Hu if not kite else 0.45 * Hu)
    bd_, bf_ = _boss(bp, p, lv, f, zb, -t / 2, min(0.4 * W, 0.75 * Hu))
    band = p["band"]
    bw = _band_width(snap(0.12 * W, 0.005, low=3 * f), f, bf_) if band else 0.0
    end_off = 0.25 * rw                                  # horizontal strap ends this far beyond the side bar axis
    rdepth = []                                          # front depth of the side-bar rivets (the strap crosses them)
    show_rivets = p["rivets"] and has_rim and not (kite and budget == "tiny")
    if show_rivets:
        rr = snap(min(0.28 * rw, 0.02), 0.001, low=max(0.006, 1.5 * f))
        cs = float(np.cos(np.pi / lv["rivet_seg"]))
        hb = h3 if kite else h2
        rh = snap(max(0.5 * rr, 1.5 * f), 0.001)
        rh = round(apart(hb + rh, depths, SG) - hb, 4)
        depths = depths + [hb + rh]
        rdepth = [] if kite else [hb + rh]
        sink = round(0.35 * rh, 4)
        prim = {"type": "cyl", "segments": lv["rivet_seg"], "size": [2 * rr, 2 * rr, rh + sink]}
        k = p["rows"]
        if kite:
            # along the point bars, from near the corner toward the tip, staying clear of x = 0
            span = 0.62 * float(np.hypot(W / 2, L))
            first = d * (float(np.hypot(W / 2, L)) - 0.1 * L)
            step = span / (k - 1)
            bp.add(PartSpec("rivets", "rivet", "point_bars", "rivet", prim, attach="bar_front_face",
                            pre=T(first[0], -(t / 2 + h3) + sink, first[2]) @ R(90, 0, 0),
                            arrays=[{"mode": "linear", "count": k, "offset": [round(-step * d[0], 4), 0.0,
                                                                              round(-step * d[2], 4)]}],
                            mirror_ops=["x"], world=np.eye(4)))
        else:
            zr0, zr1 = Hp + 0.12 * Hu, Hp + Hu - 0.12 * Hu - rw
            if band:
                # horizontal strap: end plane clear of the rivet's x flats; rows shifted until their z flats are
                # clear of the strap's two z planes
                end_off = next((c * rw for c in (0.25, 0.35, 0.15, 0.4, 0.1)
                                if _clear([c * rw], [rr, rr * cs], SG)), 0.25 * rw)
                planes = [zb, zb - 0.9 * bw]
                dz = (zr1 - zr0) / (k - 1)
                for step_i in range(40):
                    z_all = [zr0 + step_i * 0.002 + i * dz + sgn * r for i in range(k) for sgn in (-1, 1)
                             for r in (rr, rr * cs)]
                    if _clear(z_all, planes, SG):
                        zr0 += step_i * 0.002
                        break
            bp.add(PartSpec("rivets", "rivet", "side_bars", "rivet", prim, attach="bar_front_face",
                            pre=T(W / 2, -(t / 2 + h2) + sink, zr0) @ R(90, 0, 0),
                            arrays=[{"mode": "linear", "count": k, "offset": [0.0, 0.0, round(dz if band else (zr1 - zr0) / (k - 1), 4)]}],
                            mirror_ops=["x"], world=np.eye(4)))
    if band:
        pv, ph = _band_proud(max(0.5 * h1, 2 * f), [h1] + bd_, [h2] + rdepth + bd_, f)
        top = Hp + Hu + 0.25 * rw
        lo = Hp + 0.12 * Hu
        _strap(bp, "band_v", "board", (bw, top - lo), -t / 2, pv, f, (0.0, lo))
        _strap(bp, "band_h", "board", (W + 2 * end_off, round(0.9 * bw, 4)), -t / 2, ph, f, (0.0, zb - 0.45 * bw),
               max(0.003, f))
    return bp


def _blueprint(p, budget, lv):
    return _round(p, budget, lv) if p["shape"] == "round" else _pointed(p, budget, lv)


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
