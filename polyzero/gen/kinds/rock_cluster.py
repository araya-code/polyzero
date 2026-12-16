"""rock_cluster (nature): 1-8 low-subdiv icospheres / bevelled boxes / tapered slabs, scaled flat or tall and
rotated at random tilts, packed together on the ground (some stacked on a bigger rock), an optional moss patch on
a rock top and optional pebbles at the feet; 0.3-5 m across.

Tree: rock_0 (the biggest, root) -> rock_i (each child of the rock it was packed against) -> moss.
Placement by construction: every rock after the first starts outside its parent (beside it with its bottom on the
ground, or above it) and slides toward it until its shrunk vertices reach a set depth into the parent's convex
body (parts_nature_a.slide), so contact holds and the overlap stays small (never swallowed, at most a set depth
into any other rock). The moss patch slides down the rock's own up axis onto its top.

Flush rule: every rock has its own random yaw and tilts; no two rocks share a face plane.
"""
import numpy as np

from ..grammar import Blueprint, GenError, PartSpec, chance, draw, fit_budget, jitter_colour, snap
from ..parts_nature_a import Shape, centred_pose, random_rot, slide

KIND = "rock_cluster"
FAMILY = "nature"
BUDGETS = ("tiny", "small")
TAGS = ("tilted",)

THEMES = {
    "granite": {"rock": "#8A8F94", "rock2": "#72787E", "rock3": "#A4A8AA"},
    "sandstone": {"rock": "#C08457", "rock2": "#A56B44", "rock3": "#D7A77B"},
    "basalt": {"rock": "#5A5E64", "rock2": "#46494E", "rock3": "#72767C"},
    "mossy": {"rock": "#80867B", "rock2": "#6A7067", "rock3": "#989C90"},
}
THEME_NAMES = ("granite", "sandstone", "basalt", "mossy")
ACCENT = {"moss": "#5E8C34", "pebble": "#4A4541", "sand": "#CDBA8C"}

LEVELS = [
    {"uv_share": 1.0, "uv": (5, 3), "big": 1, "share": 0.0, "bseg": 1, "cuts": 0, "peb": (5, 3)},
    {"uv_share": 0.7, "uv": (6, 3), "big": 1, "share": 0.0, "bseg": 1, "cuts": 0, "peb": (5, 3)},
    {"uv_share": 0.4, "uv": (6, 4), "big": 1, "share": 0.0, "bseg": 1, "cuts": 0, "peb": (5, 3)},
    {"uv_share": 0.0, "uv": (6, 4), "big": 1, "share": 0.0, "bseg": 1, "cuts": 0, "peb": (6, 3)},
    {"uv_share": 0.0, "uv": (7, 4), "big": 2, "share": 0.2, "bseg": 1, "cuts": 0, "peb": (6, 4)},
    {"uv_share": 0.0, "uv": (7, 4), "big": 2, "share": 0.4, "bseg": 2, "cuts": 0, "peb": (6, 4)},
    {"uv_share": 0.0, "uv": (8, 5), "big": 2, "share": 0.6, "bseg": 2, "cuts": 1, "peb": (6, 4)},
    {"uv_share": 0.0, "uv": (8, 5), "big": 2, "share": 0.8, "bseg": 2, "cuts": 1, "peb": (7, 4)},
    {"uv_share": 0.0, "uv": (10, 6), "big": 2, "share": 1.0, "bseg": 2, "cuts": 2, "peb": (8, 5)},
]
START = {"tiny": 3, "small": 5}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    p["D"] = draw(rng, preset, 1.5, 0.3, 5.0, 0.15)
    p["n"] = int(rng.integers(3, 6)) if plain else int(rng.integers(1, 9))
    tw = {"plain": (1.0, 0.0, 0.0), "varied": (0.6, 0.25, 0.15), "hard": (0.45, 0.3, 0.25)}[preset]
    p["types"] = [("ico", "box", "slab")[int(rng.choice(3, p=tw))] for _ in range(8)]
    shapes = []
    for _ in range(8):
        if plain:
            shapes.append((float(rng.uniform(0.75, 1.0)), float(rng.uniform(0.6, 0.85))))
        else:
            kind = rng.choice(3, p=(0.55, 0.3, 0.15))          # normal / flat / tall
            sz = (float(rng.uniform(0.6, 1.0)), float(rng.uniform(0.32, 0.55)), float(rng.uniform(1.1, 1.7)))[kind]
            shapes.append((float(rng.uniform(0.65, 1.0)), sz))
    p["shapes"] = shapes
    p["scale"] = sorted((float(rng.uniform(0.4, 0.85)) if not plain else float(rng.uniform(0.5, 0.8))
                         for _ in range(7)), reverse=True)
    tilt = {"plain": 14.0, "varied": 30.0, "hard": 42.0}[preset]
    p["rots"] = [random_rot(rng, tilt * (0.5 if i == 0 else 1.0)) for i in range(8)]   # the big one sits steadier
    p["stack"] = [chance(rng, {"plain": 0.12, "varied": 0.25, "hard": 0.35}[preset]) for _ in range(8)]
    p["host"] = [float(rng.random()) for _ in range(8)]
    p["phase"] = float(rng.uniform(0, 360))
    p["az_jit"] = [float(rng.uniform(-25, 25)) for _ in range(8)]
    p["off"] = [(float(rng.uniform(-0.25, 0.25)), float(rng.uniform(-0.25, 0.25))) for _ in range(8)]
    p["depth"] = [float(rng.uniform(0.1, 0.2)) for _ in range(8)]
    p["lift"] = [float(rng.uniform(0.002, 0.03)) for _ in range(8)]
    p["bevel"] = [float(rng.uniform(0.15, 0.3)) for _ in range(8)]
    p["taper"] = [round(float(rng.uniform(0.5, 0.8)), 3) for _ in range(8)]
    p["moss"] = chance(rng, {"plain": 0.4, "varied": 0.4, "hard": 0.6}[preset])
    p["moss_off"] = (float(rng.uniform(-0.15, 0.15)), float(rng.uniform(-0.15, 0.15)))
    p["moss_size"] = float(rng.uniform(0.45, 0.65))
    p["pebbles"] = 0 if plain else (int(rng.integers(1, 4)) if chance(rng, 0.7 if preset == "hard" else 0.25) else 0)
    p["pebble_colour"] = "pebble" if chance(rng, 0.6) else "sand"
    theme = "granite" if plain else THEME_NAMES[int(rng.integers(0, 4))]
    base = dict(THEMES[theme], **ACCENT)
    p["colours"] = {k: jitter_colour(rng, v, 0.0 if plain else 0.08) for k, v in base.items()}
    p["shades"] = [("rock", "rock2", "rock3")[int(rng.integers(0, 3))] for _ in range(8)]
    return p


def _shape(p, i, size, lv, sub, facet):
    """Shape of rock i with bounding size `size`: icosphere (subdiv `sub`), or a faceted low uvsphere when
    `facet` (the cheapest levels), bevelled box, or tapered bevelled slab."""
    t = p["types"][i]
    sx, sy, sz = (snap(v, 0.005, 0.01) for v in size)
    if t == "ico" and facet:
        seg, rings = lv["uv"]
        return Shape({"type": "uvsphere", "segments": seg, "rings": rings, "size": [sx, sy, sz]})
    if t == "ico":
        return Shape({"type": "icosphere", "subdiv": sub, "size": [sx, sy, sz]})
    # bevel under 0.4 of a loop band (two bevels must not meet across a band: slivers)
    w = round(max(0.004, min(p["bevel"][i] * min(sx, sy, sz), 0.4 * sz / (lv["cuts"] + 1))), 4)
    det = []
    if t == "slab":
        det.append(("taper", {"axis": "z", "factor": p["taper"][i]}))
    det += [("loopcut", {"axis": "z", "position": round((j + 1) / (lv["cuts"] + 1), 4)}) for j in range(lv["cuts"])]
    det.append(("bevel", {"edges": "all", "width": w, "segments": lv["bseg"]}))
    return Shape({"type": "box", "size": [sx, sy, sz]}, det)


def _blueprint(p, budget, lv):
    D = p["D"]
    n_main = p["n"]
    n_peb = min(max(p["pebbles"], 2 if n_main == 1 else 1 if n_main == 2 else 0), 8 - n_main)
    n = n_main + n_peb
    s0 = D * (0.6 if n_main > 1 else 0.85)
    sizes = [s0] + [s0 * p["scale"][i] for i in range(n_main - 1)]
    sizes += [max(0.12 * D, 0.03) * (1.0 + 0.25 * k) for k in range(n_peb)]
    n_big = int(round(lv["share"] * n_main))
    bp = Blueprint(KIND, budget, p["colours"])
    placed = []          # (name, Placed, size, height ratio)

    def colour_of(i):
        if i >= n_main:
            if i == n_main + 1 and n_main == 1:     # a lone rock: its two pebbles in both accents
                return "sand" if p["pebble_colour"] == "pebble" else "pebble"
            return p["pebble_colour"]
        if i < 3:
            return ("rock", "rock2", "rock3")[i] if n_main >= 3 else ("rock", "rock2")[i % 2]
        return p["shades"][i]

    for i in range(n):
        s = sizes[i]
        w_ratio, h_ratio = p["shapes"][i]
        if i >= n_main:
            w_ratio, h_ratio = 0.8, 0.6
        size = (s, s * w_ratio, s * h_ratio)
        if i < n_main:
            role = "rock"
            facet = i >= n_main - int(round(lv["uv_share"] * n_main)) and i > 0
            shape = _shape(p, i, size, lv, lv["big"] if i < n_big else 1, facet)
        else:
            role = "pebble"
            seg, rings = lv["peb"]
            shape = Shape({"type": "uvsphere", "segments": seg, "rings": rings,
                           "size": [snap(v, 0.005, 0.01) for v in size]})
        rot = p["rots"][i]
        if i == 0:
            low = shape.centred((0.0, 0.0, 0.0), rot).low[2]
            body = shape.centred((0.0, 0.0, -low), rot)
            bp.add(PartSpec("rock_0", "rock", None, colour_of(0), shape.prim, attach="ground",
                            details=shape.details, world=body.pose))
            placed.append(("rock_0", body, s, h_ratio))
            continue
        res = None
        # stacking: never a tall rock, never onto a tall one (no totems)
        stack = p["stack"][i] and i < n_main and h_ratio <= 0.9
        for attempt in range(12):
            if stack and attempt < 3:
                bigger = [k for k in range(len(placed)) if placed[k][2] > 1.3 * s and placed[k][3] <= 0.9]
                if not bigger:
                    stack = False
                    continue
                k = bigger[int(p["host"][i] * len(bigger)) % len(bigger)]
                hname, hb, hs, _ = placed[k]
                ox, oy = p["off"][(i + attempt) % 8]
                ext = hb.high - hb.low
                half = shape.centred((0.0, 0.0, 0.0), rot).high[2]
                start = np.array([hb.centre[0] + ox * ext[0], hb.centre[1] + oy * ext[1], hb.high[2] + 1.05 * half])
                others = [b for nm, b, _, _ in placed if nm != hname]
                res = slide(shape, rot, start, (0.0, 0.0, -1.0), hb, p["depth"][i] * min(s, hs),
                            reach=start[2] - hb.centre[2], others=others,
                            max_other=0.3 * min(s, hs))
                attach = "stacked_on_rock"
            else:
                k = 0 if p["host"][i] < 0.45 or len(placed) == 1 else \
                    1 + int(p["host"][i] * 997) % (len(placed) - 1)
                k = (k + attempt // 2) % len(placed)
                if placed[k][1].low[2] > 0.25 * s:      # a stacked rock: nothing to pack against at ground level
                    k = 0
                hname, hb, hs, _ = placed[k]
                az = np.radians(p["phase"] + 137.5 * i + p["az_jit"][i] + 47.0 * attempt)
                d = np.array([np.cos(az), np.sin(az), 0.0])
                low = shape.centred((0.0, 0.0, 0.0), rot).low[2]
                # aim at the host's foot: the centroid of its vertices in a low band (a tilted rock's middle can
                # stand clear of the ground)
                band = hb.verts[hb.verts[:, 2] <= hb.low[2] + max(-2 * low, 0.3 * (hb.high[2] - hb.low[2]))]
                foot = band.mean(axis=0)
                far = float(np.linalg.norm(hb.high - hb.low)) + 1.5 * s
                start = np.array([foot[0], foot[1], 0.0]) + d * far
                start[2] = -low + p["lift"][i] * s + (attempt // 4) * 0.3 * s   # late tries lean on it, raised
                others = [b for nm, b, _, _ in placed if nm != hname]
                res = slide(shape, rot, start, -d, hb, p["depth"][i] * min(s, hs), reach=far, others=others,
                            max_other=0.3 * min(s, hs))
                attach = "packed_beside"
                if res is not None:   # beside, not tucked under an overhang (no rock standing on pebbles)
                    cx, cy, cz = res[0]
                    if any((top := b.top_at(cx, cy)) is not None and top > cz for _, b, _, _ in placed):
                        res = None
            if res is not None:
                break
        if res is None:
            continue
        name = f"{role}_{i}"
        bp.add(PartSpec(name, role, hname, colour_of(i), shape.prim, attach=attach, details=shape.details,
                        world=res[1].pose))
        placed.append((name, res[1], s, h_ratio))

    used = list(dict.fromkeys(bp.colours[q.colour].upper() for q in bp.parts))
    if p["moss"] or len(used) < 3:
        # on the root first, else on the next rock that takes it (largest first)
        for hname, hb, hs, _ in sorted(placed, key=lambda e: -e[2]):
            res = _moss(p, lv, hb, [b for nm, b, _, _ in placed if nm != hname])
            if res is not None:
                bp.add(PartSpec("moss", "moss", hname, "moss", res[0], attach="on_rock_top", world=res[1].pose))
                break
    used = list(dict.fromkeys(bp.colours[q.colour].upper() for q in bp.parts))
    if len(used) < 3:   # recolour a rock whose colour another rock also has with a free shade
        hexes = [bp.colours[q.colour].upper() for q in bp.parts]
        for q in reversed(bp.parts):
            if q.parent is not None and q.role in ("rock", "pebble") and hexes.count(bp.colours[q.colour].upper()) > 1:
                q.colour = next(k for k in ("rock3", "rock2", "pebble", "sand") if bp.colours[k].upper() not in used)
                break
    return bp


def _moss(p, lv, hb, others):
    """A flat moss blob slid down the rock's own up axis onto its top, 40 % of its height sunk."""
    up = hb.pose[:3, 2]
    ext = hb.high - hb.low
    wm = snap(p["moss_size"] * min(ext[0], ext[1]), 0.005, 0.02)
    hm = snap(max(0.22 * wm, 0.012), 0.005)
    msize = [wm, snap(0.85 * wm, 0.005), hm]
    prim = ({"type": "uvsphere", "segments": 6, "rings": 3, "size": msize} if lv["uv_share"] > 0
            else {"type": "icosphere", "subdiv": 1, "size": msize})
    mshape = Shape(prim)
    rot = hb.pose.copy()
    rot[:3, 3] = 0.0
    ox, oy = p["moss_off"]
    start = hb.centre + up * (ext[2] + hm) + rot[:3, 0] * ox * ext[0] + rot[:3, 1] * oy * ext[1]
    res = slide(mshape, rot, start, -up, hb, 0.4 * hm, reach=ext[2] + hm, others=others, max_other=0.6 * hm)
    return None if res is None else (prim, res[1])


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    """A cluster that cannot be built (e.g. a lone rock whose pebbles find no foothold: a 2-colour palette) is
    redrawn from the same stream: up to 4 draws, deterministic per seed."""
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
