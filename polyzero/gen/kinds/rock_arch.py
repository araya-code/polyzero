"""rock_arch (nature): two sturdy rock pillars (stones getting wider toward the ground, standing directly on
the ground or occasional low irregular rock mounds at the feet) bridged by heavy bevelled/tapered rock slabs
(span, gable, or shoulder slabs locked by a wedge-shaped keystone), leaving a clear hole; optional rubble
at the feet and moss on top; 2-10 m wide.

Tree: [mound_l ->] pillar_l0 -> pillar_l1 .. -> bridge (-> bridge_r for gable, or -> keystone -> bridge_r for
keystone) -> pillar_r(top) .. -> pillar_r0 [-> mound_r]. Rubble: child of the foot (or mound) it slid to.
Placement by construction: every pillar stone slides down onto the stone (or mound) below it (parts_nature_a.slide);
span and gable bridges rest on both supports (parts_nature_a.rest_on); keystone shoulders slide onto each pillar
and the wedge keystone settles symmetrically into both shoulders until both surfaces touch.

Flush rule: every rock and slab carries its own yaw and tilt; no two parts share a face plane.
"""
import numpy as np

from ..grammar import R, Blueprint, GenError, PartSpec, chance, draw, fit_budget, jitter_colour, snap
from ..parts_nature_a import Shape, penetration, random_rot, rest_on, slide, swallowed, touches

KIND = "rock_arch"
FAMILY = "nature"
BUDGETS = ("small", "medium")
TAGS = ("tilted", "open_frame", "hierarchy")

THEMES = {
    "granite": {"rock": "#8A8F94", "rock2": "#747A80", "rock3": "#A2A6AA"},
    "sandstone": {"rock": "#C89B70", "rock2": "#B4845B", "rock3": "#D9B48E"},
    "redrock": {"rock": "#B3684F", "rock2": "#9A5540", "rock3": "#C88168"},
    "limestone": {"rock": "#BDB8A8", "rock2": "#A49F8F", "rock3": "#D2CEC0"},
}
THEME_NAMES = ("granite", "sandstone", "redrock", "limestone")
ACCENT = {"moss": "#5E8C34", "lichen": "#B8B04A"}

LEVELS = [
    {"sub": 1, "rub": ("uv", 5, 3), "bseg": 1, "sbseg": 1, "cuts": 0, "scuts": 0},
    {"sub": 1, "rub": ("uv", 6, 4), "bseg": 1, "sbseg": 1, "cuts": 0, "scuts": 1},
    {"sub": 1, "rub": ("ico", 1), "bseg": 1, "sbseg": 1, "cuts": 0, "scuts": 1},
    {"sub": 1, "rub": ("ico", 1), "bseg": 2, "sbseg": 1, "cuts": 0, "scuts": 1},
    {"sub": 1, "rub": ("ico", 2), "bseg": 2, "sbseg": 1, "cuts": 1, "scuts": 1},
    {"sub": 2, "rub": ("ico", 2), "bseg": 2, "sbseg": 1, "cuts": 1, "scuts": 2},
    {"sub": 2, "rub": ("ico", 2), "bseg": 2, "sbseg": 1, "cuts": 1, "scuts": 3},
    {"sub": 2, "rub": ("ico", 2), "bseg": 2, "sbseg": 2, "cuts": 1, "scuts": 1},
    {"sub": 2, "rub": ("ico", 2), "bseg": 1, "sbseg": 1, "cuts": 2, "scuts": 2},
    {"sub": 2, "rub": ("ico", 2), "bseg": 1, "sbseg": 2, "cuts": 2, "scuts": 1},
]
START = {"small": 2, "medium": 5}
MAX_PARTS = {"small": 24, "medium": 48}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    med = budget == "medium"
    p["W"] = draw(rng, preset, 4.5, 2.2, 10.0, 0.15)
    p["gap"] = draw(rng, preset, 0.37, 0.29, 0.44)                 # x W
    p["depth"] = draw(rng, preset, 1.05, 0.86, 1.28)               # pillar depth / pillar width
    p["Hp"] = draw(rng, preset, 1.18, 0.94, 1.50)                  # pillar height / gap
    jit = {"plain": 0.06, "varied": 0.15, "hard": 0.22}[preset]
    p["Hr"] = 1.0 + float(rng.uniform(-jit, jit))                  # right pillar height / left
    # compute stone count from H / pw so stones stay chunky rather than vertical eggs
    g = p["gap"] * p["W"]
    pw = (p["W"] - g) / 2
    h_max = p["Hp"] * g * max(1.0, p["Hr"])
    lo = max(2 if (h_max / pw <= 1.55 and not plain) else 3, int(np.ceil(h_max / (0.85 * pw))))
    hi = 4 if not med else 5
    lo = min(lo, hi)
    p["k"] = (lo, lo) if plain else (int(rng.integers(lo, hi + 1)), int(rng.integers(lo, hi + 1)))

    # pillar stone shapes & monotonic narrowing toward the top
    p["w_bot"] = [float(rng.uniform(1.20, 1.42)) for _ in range(2)]
    p["w_top"] = [float(rng.uniform(0.82, 0.96)) for _ in range(2)]
    p["d_bot"] = [float(rng.uniform(1.12, 1.32)) for _ in range(2)]
    p["d_top"] = [float(rng.uniform(0.82, 0.98)) for _ in range(2)]
    p["types"] = [["box" if (j == 0 or j == 5 or chance(rng, 0.85)) else "ico" for j in range(6)] for _ in range(2)]
    p["w_jit"] = [[float(rng.uniform(0.94, 1.06)) for _ in range(6)] for _ in range(2)]
    p["h_jit"] = [[float(rng.uniform(0.88, 1.12)) for _ in range(6)] for _ in range(2)]
    p["taper"] = [[round(float(rng.uniform(0.68, 0.85)), 3) for _ in range(6)] for _ in range(2)]
    p["bevel"] = [float(rng.uniform(0.18, 0.28)) for _ in range(16)]
    p["foot_rot"] = [random_rot(rng, 4.0 if plain else 7.0, False) @ R(0, 0, float(rng.uniform(-30, 30)))
                     for _ in range(2)]
    for s in range(2):
        if abs(p["foot_rot"][s][0, 1]) < 0.05:
            p["foot_rot"][s] = p["foot_rot"][s] @ R(0, 0, 12.0 if s == 0 else -12.0)
    tilt = {"plain": 6.0, "varied": 13.0, "hard": 20.0}[preset]
    p["rots"] = [[random_rot(rng, tilt) for _ in range(6)] for _ in range(2)]
    p["top_rot"] = [random_rot(rng, 5.0 if plain else 10.0) for _ in range(2)]
    off_max = 0.04 if plain else 0.08
    p["off"] = [[(float(rng.uniform(-off_max, off_max)), float(rng.uniform(-off_max, off_max))) for _ in range(6)]
                for _ in range(2)]
    p["sink"] = [[float(rng.uniform(0.16, 0.24)) for _ in range(6)] for _ in range(2)]

    # occasional low, broad, irregular rock mounds under the feet (never a flat rectangular plate)
    p["mounds"] = (not plain) and chance(rng, 0.30)
    p["mound_side"] = int(rng.choice(3, p=(0.55, 0.22, 0.23)))     # 0: both feet, 1: left, 2: right
    p["mound_scale"] = [(float(rng.uniform(1.42, 1.72)), float(rng.uniform(1.35, 1.64)),
                         float(rng.uniform(0.24, 0.36))) for _ in range(2)]
    p["mound_rot"] = [random_rot(rng, 6.0) for _ in range(2)]

    # bridge style and heavy irregular rock slabs
    styles = ("span", "gable", "keystone")
    sp = (0.40, 0.35, 0.25) if plain else (0.35, 0.35, 0.30)
    p["style"] = styles[int(rng.choice(3, p=sp))]
    p["over_l"] = float(rng.uniform(-0.04, 0.12))                  # short overhang past outer pillar top (x pw)
    p["over_r"] = float(rng.uniform(-0.04, 0.12))
    p["slab_d"] = float(rng.uniform(0.84, 1.04))
    p["slab_t"] = draw(rng, preset, 0.62, 0.46, 0.86)              # heavy rock thickness: 0.46-0.86 x pillar width
    p["slab_taper"] = (round(float(rng.uniform(0.66, 0.84)), 3), round(float(rng.uniform(0.68, 0.85)), 3))
    p["slab_bevel"] = (float(rng.uniform(0.24, 0.31)), float(rng.uniform(0.24, 0.31)))
    p["slab_cut"] = round(float(rng.uniform(0.36, 0.64)), 3)
    y_max = 5.0 if plain else 11.0
    r_max = 3.5 if plain else 8.0
    p["slab_yaw"] = (float(rng.uniform(-y_max, y_max)), float(rng.uniform(-y_max, y_max)))
    p["slab_roll"] = (float(rng.uniform(-r_max, r_max)), float(rng.uniform(-r_max, r_max)))
    p["gable"] = float(rng.uniform(17, 27))
    p["key_slope"] = float(rng.uniform(9, 18))
    p["key_gap"] = float(rng.uniform(0.09, 0.14))                  # half gap at crown (x g)
    p["key_taper"] = round(float(rng.uniform(1.42, 1.72)), 3)
    p["key_h"] = float(rng.uniform(1.12, 1.28))                    # x slab thickness
    p["key_tilt"] = float(rng.uniform(-4, 4))

    n_r = (int(rng.integers(2, 6)) if med else int(rng.integers(1, 4))) if not plain else (2 if med else 1)
    p["n_rubble"] = n_r
    p["rubble"] = [(float(rng.uniform(0.25, 0.50)), float(rng.uniform(-78, 78)), int(rng.integers(0, 2)),
                    float(rng.uniform(0.50, 0.78))) for _ in range(8)]
    p["rub_rot"] = [random_rot(rng, 22.0) for _ in range(8)]
    p["rub_box"] = [chance(rng, 0.55) for _ in range(8)]
    p["moss"] = chance(rng, {"plain": 0.25, "varied": 0.40, "hard": 0.55}[preset])
    p["moss_c"] = "moss" if chance(rng, 0.7) else "lichen"
    p["moss_off"] = float(rng.uniform(-0.22, 0.22))

    theme = "sandstone" if plain else THEME_NAMES[int(rng.integers(0, 4))]
    colours = {k: jitter_colour(rng, v, 0.0 if plain else 0.06) for k, v in THEMES[theme].items()}
    colours.update({k: jitter_colour(rng, v, 0.0 if plain else 0.06) for k, v in ACCENT.items()})
    p["colours"] = colours
    p["shades"] = [("rock", "rock2", "rock3")[int(rng.integers(0, 3))] for _ in range(16)]
    p["slab_c"] = ("rock", "rock2", "rock3")[int(rng.integers(0, 3))] if not plain else "rock2"
    p["key_c"] = "rock3" if p["slab_c"] != "rock3" else "rock"
    return p


def _pillar_rock(p, side, j, k, size, lv):
    sx, sy, sz = (snap(v, 0.005, 0.01) for v in size)
    kind = p["types"][side][j]
    # never stretch an icosphere vertically like a sphere or egg; keep top rock flat-topped for bridge contact
    if kind == "ico" and j < k - 1 and sz <= 0.72 * min(sx, sy):
        return Shape({"type": "icosphere", "subdiv": 1, "size": [sx, sy, sz]})
    b = p["bevel"][(side * 6 + j) % 16]
    w = round(max(0.005, min(b * min(sx, sy, sz), 0.22 * sz / (lv["cuts"] + 1))), 4)
    # 2-segment bevel corners produce sliver triangles when bevel width is close to the Judge's feature floor
    bseg = 1 if (lv["cuts"] >= 2 or (lv["cuts"] >= 1 and w < 0.007 * p["W"])) else lv["bseg"]
    det = [("taper", {"axis": "z", "factor": p["taper"][side][j]})]
    det += [("loopcut", {"axis": "z", "position": round((c + 1) / (lv["cuts"] + 1), 4)}) for c in range(lv["cuts"])]
    det.append(("bevel", {"edges": "all", "width": w, "segments": bseg}))
    return Shape({"type": "box", "size": [sx, sy, sz]}, det)


def _rubble_shape(p, i, size, lv):
    sx, sy, sz = (snap(v, 0.005, 0.01) for v in size)
    if p["rub_box"][i]:
        w = round(max(0.004, 0.22 * min(sx, sy, sz)), 4)
        det = [("taper", {"axis": "z", "factor": 0.72}),
               ("bevel", {"edges": "all", "width": w, "segments": 1})]
        return Shape({"type": "box", "size": [sx, sy, sz]}, det)
    spec = lv["rub"]
    if spec[0] == "uv":
        return Shape({"type": "uvsphere", "segments": spec[1], "rings": spec[2], "size": [sx, sy, sz]})
    return Shape({"type": "icosphere", "subdiv": spec[1], "size": [sx, sy, sz]})


def _mound_shape(p, side, pw, dy, lv):
    sx = snap(pw * p["mound_scale"][side][0], 0.005, 0.02)
    sy = snap(dy * p["mound_scale"][side][1], 0.005, 0.02)
    sz = snap(pw * p["mound_scale"][side][2], 0.005, 0.02)
    return Shape({"type": "icosphere", "subdiv": lv["sub"], "size": [sx, sy, sz]})


def _slab(size, lv, bevel, taper_z, cut_pos=0.5):
    sx, sy, sz = (snap(v, 0.005, 0.01) for v in size)
    det = [("taper", {"axis": "z", "factor": taper_z})]
    cuts = lv["scuts"]
    min_seg = sx / (cuts + 1)
    if cuts == 1:
        det.append(("loopcut", {"axis": "x", "position": cut_pos}))
        min_seg = sx * min(cut_pos, 1.0 - cut_pos)
    else:
        for c in range(cuts):
            det.append(("loopcut", {"axis": "x", "position": round((c + 1) / (cuts + 1), 4)}))
    w = round(max(0.005, min(bevel * min(sy, sz), 0.20 * min_seg, 0.22 * sz)), 4)
    det.append(("bevel", {"edges": "all", "width": w, "segments": lv["sbseg"]}))
    return Shape({"type": "box", "size": [sx, sy, sz]}, det)


def _keystone_shape(size, lv, taper_z):
    sx, sy, sz = (snap(v, 0.005, 0.01) for v in size)
    w = round(max(0.005, 0.22 * min(sx, sy, sz)), 4)
    det = [("taper", {"axis": "z", "factor": taper_z}),
           ("bevel", {"edges": "all", "width": w, "segments": 1})]
    return Shape({"type": "box", "size": [sx, sy, sz]}, det)


def _tilt_y(yaw, roll=0.0):
    return lambda t: R(0, 0, yaw) @ R(0, t, 0) @ R(roll, 0, 0)


def _wedge_between(shape, rot, x_mid, z_mid, b1, b2, d_sink, half_span):
    """Settle a tapered wedge keystone between two shoulder slabs (b1 left, b2 right) so both touch cleanly."""
    def solve_x(z):
        lo, hi = x_mid - half_span, x_mid + half_span
        for _ in range(16):
            mid = (lo + hi) / 2
            body = shape.centred((mid, 0.0, z), rot)
            if penetration(body, b1) > penetration(body, b2):
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    z_hi = z_mid + 0.9 * shape.height
    z_lo = z_mid - 0.55 * shape.height
    target = d_sink
    for _ in range(4):
        lo, hi = z_lo, z_hi
        for _ in range(16):
            mid = (lo + hi) / 2
            xm = solve_x(mid)
            body = shape.centred((xm, 0.0, mid), rot)
            pmin = min(penetration(body, b1), penetration(body, b2))
            if pmin >= target:
                lo = mid
            else:
                hi = mid
        xm = solve_x(lo)
        body = shape.centred((xm, 0.0, lo), rot)
        if touches(body, b1, 0.5) and touches(body, b2, 0.5) and not swallowed(body, b1) and not swallowed(body, b2):
            return body
        target *= 1.5
    return None


def _blueprint(p, budget, lv):
    W = p["W"]
    g = snap(p["gap"] * W, 0.01)
    pw = (W - g) / 2
    dy = pw * p["depth"]
    H = [p["Hp"] * g, p["Hp"] * g * p["Hr"]]
    bp = Blueprint(KIND, budget, p["colours"])
    specs = []          # (name, role, colour, Shape, Placed, attach)
    bodies = {}

    mounds = [None, None]
    if p["mounds"]:
        use = (True, True) if p["mound_side"] == 0 else (p["mound_side"] == 1, p["mound_side"] == 2)
        for side, sign in ((0, -1.0), (1, 1.0)):
            if not use[side]:
                continue
            mshape = _mound_shape(p, side, pw, dy, lv)
            x0 = sign * (g / 2 + pw / 2)
            # check clearance so mounds never cross the archway gap toward each other
            if mshape.prim["size"][0] > g * 0.75 + pw:
                continue
            mrot = p["mound_rot"][side]
            low = mshape.centred((x0, 0.0, 0.0), mrot).low[2]
            mbody = mshape.centred((x0, 0.0, -low), mrot)
            mname = f"mound_{'lr'[side]}"
            mounds[side] = (mname, mshape, mbody)
            bodies[mname] = mbody

    # pillars, bottom up: strictly wider toward the ground
    pillars = [[], []]
    for side, sign in ((0, -1.0), (1, 1.0)):
        k = p["k"][side]
        x0 = sign * (g / 2 + pw / 2)
        ws = np.linspace(p["w_bot"][side], p["w_top"][side], k) * pw
        ds = np.linspace(p["d_bot"][side], p["d_top"][side], k) * dy
        for j in range(1, k):
            boost = 1.12 if (p["types"][side][j] == "ico" and j < k - 1) else 1.0
            ws[j] = min(ws[j] * p["w_jit"][side][j] * boost, 0.94 * ws[j - 1])
            ds[j] = min(ds[j] * p["w_jit"][side][j] * boost, 0.95 * ds[j - 1])
        hs = [min(H[side] / k * (1.14 - 0.08 * j) * p["h_jit"][side][j], 1.02 * min(ws[j], ds[j]))
              for j in range(k)]
        # keep total pillar height close to H[side] without stretching stones into eggs
        scale_h = H[side] / max(sum(hs) * (1.0 - 0.14), 1e-3)
        if scale_h < 1.0:
            hs = [h * scale_h for h in hs]
        for j in range(k):
            size = (ws[j], ds[j], hs[j])
            shape = _pillar_rock(p, side, j, k, size, lv)
            rot = p["foot_rot"][side] if j == 0 else (p["top_rot"][side] if j == k - 1 else p["rots"][side][j])
            ox, oy = (0.0, 0.0) if j == 0 else p["off"][side][j]
            x, y = x0 + ox * pw, oy * dy
            other = [b for _, b in pillars[1 - side]]
            if mounds[1 - side] is not None:
                other.append(mounds[1 - side][2])
            below = pillars[side][-1][1] if j else (mounds[side][2] if mounds[side] is not None else None)
            if below is None:
                low = shape.centred((x, y, 0.0), rot).low[2]
                body = shape.centred((x, y, -low), rot)
            else:
                half = shape.centred((0.0, 0.0, 0.0), rot).high[2]
                start = np.array([x, y, below.high[2] + 1.05 * half])
                depth = p["sink"][side][j] * (hs[j] if j else min(hs[j], 0.8 * (below.high[2] - below.low[2])))
                res = slide(shape, rot, start, (0.0, 0.0, -1.0), below, depth,
                            start[2] - below.centre[2], others=other, max_other=0.0)
                if res is None:
                    raise GenError("rock_arch: pillar rock does not settle")
                body = res[1]
            if any(b.depth(body.verts).max() > 0 for b in other):
                raise GenError("rock_arch: pillars touch")
            name = f"pillar_{'lr'[side]}{j}"
            pillars[side].append((name, body))
            colour = p["shades"][side * 6 + j]
            attach = "stacked" if (j or mounds[side] is not None) else "ground"
            specs.append((name, "rock", colour, shape, body, attach))
            bodies[name] = body

    lt, rt = pillars[0][-1][1], pillars[1][-1][1]
    th = max(p["slab_t"] * pw, 0.08)
    sd = dy * p["slab_d"]
    bridge = []         # (name, role, colour, Shape, Placed, attach, parent)
    if p["style"] == "span":
        pa, pb = lt.verts[int(np.argmax(lt.verts[:, 2]))], rt.verts[int(np.argmax(rt.verts[:, 2]))]
        slope = np.arctan2(abs(pa[2] - pb[2]), max(pb[0] - pa[0], 1e-3))
        x_lo = min(lt.low[0] - p["over_l"] * pw, pa[0] - 0.12 * pw)
        x_hi = max(rt.high[0] + p["over_r"] * pw, pb[0] + 0.12 * pw)
        L = (x_hi - x_lo) / np.cos(slope) + 0.04 * pw
        shape = _slab((L, sd, th), lv, p["slab_bevel"][0], p["slab_taper"][0], p["slab_cut"])
        res = rest_on(shape, _tilt_y(p["slab_yaw"][0], p["slab_roll"][0]), ((x_lo + x_hi) / 2, 0.0, 0.0),
                      (lt, rt), -40.0, 40.0, max(0.005, 0.08 * th))
        if res is None:
            raise GenError("rock_arch: span does not rest on both pillars")
        bridge.append(("bridge", "slab", p["slab_c"], shape, res[2], "rests_on_pillars", pillars[0][-1][0]))
    elif p["style"] == "gable":
        a = np.radians(p["gable"])
        x_lo = min(lt.low[0] - p["over_l"] * pw, lt.centre[0] - 0.35 * pw)
        x_hi = 0.05 * g
        L1 = (x_hi - x_lo) / np.cos(a)
        shape1 = _slab((L1, sd, th), lv, p["slab_bevel"][0], p["slab_taper"][0], p["slab_cut"])
        rot1 = _tilt_y(p["slab_yaw"][0], p["slab_roll"][0])(-p["gable"])
        half = shape1.centred((0.0, 0.0, 0.0), rot1).high[2]
        start = np.array([(x_lo + x_hi) / 2, 0.0, lt.high[2] + 1.05 * half])
        res1 = slide(shape1, rot1, start, (0.0, 0.0, -1.0), lt, max(0.005, 0.10 * th), start[2] - lt.centre[2],
                     others=[rt], max_other=0.0)
        if res1 is None:
            raise GenError("rock_arch: gable slab does not settle")
        b1 = res1[1]
        pa, pb = b1.verts[int(np.argmax(b1.verts[:, 2]))], rt.verts[int(np.argmax(rt.verts[:, 2]))]
        slope = np.arctan2(max(pa[2] - pb[2], 0.0), max(pb[0] - pa[0], 1e-3))
        x2_lo = min(pa[0], 0.0) - 0.03 * g
        x2_hi = max(rt.high[0] + p["over_r"] * pw, pb[0] + 0.12 * pw)
        L2 = (x2_hi - x2_lo) / np.cos(slope) + 0.04 * pw
        shape2 = _slab((L2, sd * 0.96, th), lv, p["slab_bevel"][1], p["slab_taper"][1], p["slab_cut"])
        res2 = rest_on(shape2, _tilt_y(p["slab_yaw"][1], p["slab_roll"][1]), ((x2_lo + x2_hi) / 2, 0.0, 0.0),
                       (b1, rt), 0.0, 55.0, max(0.005, 0.08 * th))
        if res2 is None:
            raise GenError("rock_arch: gable second slab does not rest")
        bridge.append(("bridge", "slab", p["slab_c"], shape1, b1, "rests_on_pillar", pillars[0][-1][0]))
        bridge.append(("bridge_r", "slab", p["slab_c"], shape2, res2[2], "rests_on_bridge_and_pillar", "bridge"))
    else:
        # keystone style: two rising shoulder slabs locking a real wedge-shaped keystone block between them
        a1 = np.radians(p["key_slope"])
        x1_lo = min(lt.low[0] - p["over_l"] * pw, lt.centre[0] - 0.35 * pw)
        x1_hi = -p["key_gap"] * g
        if x1_hi - x1_lo < 0.35 * pw:
            raise GenError("rock_arch: shoulder slab too short")
        L1 = (x1_hi - x1_lo) / np.cos(a1)
        shape1 = _slab((L1, sd, th), lv, p["slab_bevel"][0], p["slab_taper"][0], p["slab_cut"])
        rot1 = _tilt_y(p["slab_yaw"][0], p["slab_roll"][0])(-p["key_slope"])
        half1 = shape1.centred((0.0, 0.0, 0.0), rot1).high[2]
        start1 = np.array([(x1_lo + x1_hi) / 2, 0.0, lt.high[2] + 1.05 * half1])
        res1 = slide(shape1, rot1, start1, (0.0, 0.0, -1.0), lt, max(0.005, 0.10 * th),
                     start1[2] - lt.centre[2], others=[rt], max_other=0.0)
        if res1 is None:
            raise GenError("rock_arch: keystone left shoulder does not settle")
        b1 = res1[1]
        in_l = b1.verts[b1.verts[:, 0] >= b1.high[0] - 0.08 * L1]
        z_l = float(in_l[:, 2].mean())

        x2_lo = p["key_gap"] * g
        x2_hi = max(rt.high[0] + p["over_r"] * pw, rt.centre[0] + 0.35 * pw)
        if x2_hi - x2_lo < 0.35 * pw:
            raise GenError("rock_arch: right shoulder too short")
        # aim right shoulder inner end toward z_l
        a2_deg = float(np.clip(np.degrees(np.arctan2(z_l - rt.high[2] - 0.35 * th, max(rt.centre[0] - x2_lo, 1e-2))),
                               5.0, 26.0))
        L2 = (x2_hi - x2_lo) / np.cos(np.radians(a2_deg))
        shape2 = _slab((L2, sd * 0.98, th), lv, p["slab_bevel"][1], p["slab_taper"][1], p["slab_cut"])
        rot2 = _tilt_y(p["slab_yaw"][1], p["slab_roll"][1])(a2_deg)
        half2 = shape2.centred((0.0, 0.0, 0.0), rot2).high[2]
        start2 = np.array([(x2_lo + x2_hi) / 2, 0.0, rt.high[2] + 1.05 * half2])
        res2 = slide(shape2, rot2, start2, (0.0, 0.0, -1.0), rt, max(0.005, 0.10 * th),
                     start2[2] - rt.centre[2], others=[lt, b1], max_other=0.0)
        if res2 is None:
            raise GenError("rock_arch: keystone right shoulder does not settle")
        b2 = res2[1]
        in_r = b2.verts[b2.verts[:, 0] <= b2.low[0] + 0.08 * L2]
        gap_k = float(b2.low[0] - b1.high[0])
        if gap_k < 0.12 * g:
            raise GenError("rock_arch: keystone gap too narrow")
        w_bot = max(0.88 * gap_k, 0.22 * pw)
        if w_bot * p["key_taper"] < gap_k + 0.22 * pw:
            w_bot = (gap_k + 0.22 * pw) / p["key_taper"]
        hk = max(p["key_h"] * th, 0.50 * pw)
        kshape = _keystone_shape((w_bot, sd * 1.04, hk), lv, p["key_taper"])
        krot = R(0, p["key_tilt"], (p["slab_yaw"][0] + p["slab_yaw"][1]) * 0.4)
        z_mid = 0.5 * (z_l + float(in_r[:, 2].mean())) + 0.08 * th
        x_mid = 0.5 * (float(b1.high[0]) + float(b2.low[0]))
        kbody = _wedge_between(kshape, krot, x_mid, z_mid, b1, b2, max(0.006, 0.08 * gap_k), 0.45 * gap_k)
        if kbody is None:
            raise GenError("rock_arch: keystone does not wedge")
        bridge.append(("bridge", "slab", p["slab_c"], shape1, b1, "rests_on_pillar", pillars[0][-1][0]))
        bridge.append(("keystone", "keystone", p["key_c"], kshape, kbody, "wedged_between_slabs", "bridge"))
        bridge.append(("bridge_r", "slab", p["slab_c"], shape2, b2, "holds_keystone", "keystone"))

    for name, _, _, _, body, _, _ in bridge:
        for side in range(2):
            if mounds[side] is not None and mounds[side][2].depth(body.verts).max() > 0:
                raise GenError("rock_arch: bridge cuts mound")
        bodies[name] = body

    extra = []          # (name, role, colour, Shape, Placed, attach, parent)
    used = len(bridge) + sum(len(s) for s in pillars) + sum(m is not None for m in mounds)
    # rubble at the feet: slid in along the ground toward a foot (or mound), outside the hole
    for i in range(p["n_rubble"]):
        if used + 2 > MAX_PARTS[budget]:
            break
        frac, az, side, sq = p["rubble"][i]
        foot_name, foot = pillars[side][0]
        target_name, target = (mounds[side][0], mounds[side][2]) if mounds[side] is not None else (foot_name, foot)
        s = frac * pw
        shape = _rubble_shape(p, i, (s, s * 0.85, s * sq), lv)
        rot = p["rub_rot"][i]
        out = np.radians(az + (180.0 if side == 0 else 0.0))
        d = np.array([np.cos(out), np.sin(out), 0.0])
        far = W + s
        half = -shape.centred((0.0, 0.0, 0.0), rot).low[2]
        start = np.array([target.centre[0], target.centre[1], 0.0]) + d * far + np.array([0.0, 0.0, half + 0.002])
        others = [b for b in bodies.values() if b is not target] + [e[4] for e in extra]
        res = slide(shape, rot, start, -d, target, 0.16 * s, far, others=others, max_other=0.22 * s)
        if res is None:
            continue
        extra.append((f"rubble_{i}", "rubble", ("rock2", "rock3")[i % 2], shape, res[1], "at_foot", target_name))
        used += 1

    if p["moss"] and used < MAX_PARTS[budget]:
        host_entry = bridge[0]
        hname, host = host_entry[0], host_entry[4]
        ms = 0.55 * min(pw, sd)
        mshape = Shape({"type": "icosphere", "subdiv": 1,
                        "size": [snap(ms, 0.005, 0.01), snap(0.82 * ms, 0.005, 0.01), snap(0.32 * ms, 0.005, 0.01)]})
        rot = R(0, 0, p["slab_yaw"][0] * 2.5)
        cx = float(host.centre[0]) + p["moss_off"] * pw
        zt = host.top_at(cx, float(host.centre[1]))
        if zt is not None:
            start = np.array([cx, float(host.centre[1]), zt + 0.3 * ms])
            others = [b for nm, b in bodies.items() if nm != hname] + [e[4] for e in extra]
            res = slide(mshape, rot, start, (0.0, 0.0, -1.0), host, 0.38 * 0.32 * ms, start[2] - host.centre[2],
                        others=others, max_other=0.0)
            if res is not None:
                extra.append(("moss", "moss", p["moss_c"], mshape, res[1], "on_top", hname))

    # guarantee 3-6 distinct palette colours across emitted parts
    emitted = []
    by = {s[0]: s for s in specs}
    if mounds[0] is not None:
        emitted.append((mounds[0][0], "bedrock", "rock2", mounds[0][1], mounds[0][2], "ground", None))
    for j, (name, _) in enumerate(pillars[0]):
        parent = (mounds[0][0] if mounds[0] is not None else None) if j == 0 else pillars[0][j - 1][0]
        emitted.append((*by[name], parent))
    for item in bridge:
        emitted.append(item)
    prev = bridge[-1][0]
    for name, _ in reversed(pillars[1]):
        n, role, colour, shape, body, _ = by[name]
        emitted.append((n, role, colour, shape, body,
                        "hangs_from_bridge" if prev.startswith(("bridge", "keystone")) else "stacked", prev))
        prev = name
    if mounds[1] is not None:
        emitted.append((mounds[1][0], "bedrock", "rock2", mounds[1][1], mounds[1][2], "under_foot", prev))
    for item in extra:
        emitted.append(item)

    used_cols = list(dict.fromkeys(bp.colours[item[2]].upper() for item in emitted))
    if len(used_cols) < 3:
        for idx, item in enumerate(emitted):
            if item[1] == "rock":
                for cand in ("rock", "rock2", "rock3"):
                    if bp.colours[cand].upper() not in used_cols:
                        emitted[idx] = (item[0], item[1], cand, item[3], item[4], item[5], item[6])
                        used_cols.append(bp.colours[cand].upper())
                        break
            if len(used_cols) >= 3:
                break

    for name, role, colour, shape, body, attach, parent in emitted:
        bp.add(PartSpec(name, role, parent, colour, shape.prim, attach=attach, details=shape.details,
                        world=body.pose))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    """A stack that does not settle (a rock that would touch the other pillar, a slab or keystone that cannot
    settle) is redrawn from the same stream: up to 4 draws, deterministic per seed."""
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    err = None
    for _ in range(4):
        p = _params(rng, budget, preset)
        try:
            prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
            return prog, bp
        except GenError as e:
            err = e
    raise err
