"""bush (nature): a central squashed icosphere lobe with 3-9 lobes of varied size in a loose ring around it (a
radial-array ring of equal lobes, optionally a second smaller ring between them, or a hand-placed loose ring of
varied lobes), an optional top lobe, optional berries or flowers on the lobes; 0.4-2 m.

Tree: centre (root) -> ring_a / ring_b (radial arrays) or lobe_i (loose) -> berries_a (radial array, one per ring
lobe) or berry_j / flower_j; centre -> top.
Placement by construction (parts_nature_a.slide): every lobe starts outside the centre lobe and slides toward its
axis until its shrunk vertices reach a set depth into it; for a radial ring every copy is checked and the ring
radius is the smallest that reaches (so every copy touches), and copies are kept apart (the Judge's same-part
rule: base half-width under the ring's r sin(pi / m) with a margin). Berries and flowers slide onto their lobe
along its outward normal; a deco that would hide in another lobe is dropped.

Flush rule: lobes are icospheres / low uvspheres with their own yaws; deco discs are tilted to the lobe surface.
"""
import numpy as np

from ..grammar import R, T, Blueprint, GenError, PartSpec, chance, draw, fit_budget, jitter_colour, snap, snap_angle
from ..parts_nature_a import Shape, aim, penetration, slide, swallowed, touches

KIND = "bush"
FAMILY = "nature"
BUDGETS = ("tiny", "small")
TAGS = ("array", "hierarchy")

BASE = {"leaf": "#4C8A3F", "leaf2": "#3B7334", "leaf3": "#63A24B", "berry_red": "#C0343C",
        "berry_blue": "#4A55B0", "berry_purple": "#7B3F8F", "flower_pink": "#F2A2C6", "flower_white": "#F4F0E2",
        "flower_yellow": "#F2C94C", "autumn": "#C9822E", "autumn2": "#A65A28"}
DECO_COLOURS = {"berry": ("berry_red", "berry_blue", "berry_purple"),
                "flower": ("flower_pink", "flower_white", "flower_yellow")}

# lobe prims per level: ("uv", seg, rings) or ("ico", subdiv)
LEVELS = [
    {"centre": ("uv", 6, 4), "ring": ("uv", 5, 3), "top": ("uv", 6, 3), "deco": ("uv", 5, 3), "fseg": 5},
    {"centre": ("ico", 1), "ring": ("uv", 6, 3), "top": ("uv", 6, 4), "deco": ("uv", 5, 3), "fseg": 5},
    {"centre": ("ico", 1), "ring": ("uv", 6, 4), "top": ("ico", 1), "deco": ("uv", 5, 3), "fseg": 5},
    {"centre": ("ico", 1), "ring": ("uv", 8, 4), "top": ("ico", 1), "deco": ("uv", 6, 3), "fseg": 6},
    {"centre": ("ico", 1), "ring": ("ico", 1), "top": ("ico", 1), "deco": ("uv", 6, 4), "fseg": 6},
    {"centre": ("ico", 2), "ring": ("ico", 1), "top": ("ico", 1), "deco": ("uv", 6, 4), "fseg": 6},
    {"centre": ("ico", 2), "ring": ("ico", 1), "top": ("ico", 2), "deco": ("ico", 1), "fseg": 7},
    {"centre": ("ico", 2), "ring": ("ico", 2), "top": ("ico", 2), "deco": ("ico", 1), "fseg": 8},
]
START = {"tiny": 2, "small": 5}
MAX_PARTS = {"tiny": 12, "small": 24}


def _prim(spec, size):
    size = [snap(v, 0.005, 0.01) for v in size]
    if spec[0] == "uv":
        return {"type": "uvsphere", "segments": spec[1], "rings": spec[2], "size": size}
    return {"type": "icosphere", "subdiv": spec[1], "size": size}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    p["H"] = draw(rng, preset, 1.0, 0.4, 2.0, 0.1)
    p["ratio"] = draw(rng, preset, 1.35, 1.1, 1.8, 0.06)          # width / height
    p["centre_w"] = draw(rng, preset, 0.62, 0.55, 0.72)            # x W
    p["squash"] = draw(rng, preset, 0.85, 0.72, 0.95)
    p["mode"] = "array" if plain or chance(rng, 0.55 if preset == "varied" else 0.6) else "loose"
    p["m"] = int(rng.integers(4, 7)) if plain else int(rng.integers(3, 10))
    p["two_rings"] = not plain and p["mode"] == "array" and p["m"] <= 6 and chance(rng, 0.35)
    p["m_b"] = int(rng.integers(max(3, p["m"] - 2), p["m"] + 1))
    p["lobe"] = draw(rng, preset, 0.6, 0.48, 0.75)                 # ring lobe width / centre width
    p["lobe_b"] = float(rng.uniform(0.55, 0.75))                    # ring b lobe / ring a lobe
    p["lobe_sq"] = draw(rng, preset, 0.85, 0.72, 0.95)
    p["raise"] = 0.0 if plain else float(rng.uniform(0.0, 0.25))   # ring lifted (x H)
    p["raise_b"] = float(rng.uniform(0.3, 0.5))
    p["depth"] = float(rng.uniform(0.06, 0.12))
    p["phase"] = snap_angle(float(rng.uniform(0, 360)))
    p["yaws"] = [snap_angle(float(rng.uniform(0, 360))) for _ in range(12)]
    p["sizes"] = [float(rng.uniform(0.75, 1.2)) for _ in range(9)]
    p["az_jit"] = [float(rng.uniform(-0.3, 0.3)) for _ in range(9)]
    p["z_jit"] = [float(rng.uniform(0.0, 0.2)) for _ in range(9)]
    p["top"] = plain or chance(rng, 0.6)
    p["top_off"] = (float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.12, 0.12)))
    p["top_size"] = draw(rng, preset, 0.62, 0.5, 0.75)
    deco = not plain and chance(rng, 0.5 if preset == "varied" else 1.0)
    p["deco"] = ("berry" if chance(rng, 0.55) else "flower") if deco else None
    p["deco_colour"] = int(rng.integers(0, 3))
    p["deco_size"] = float(rng.uniform(0.12, 0.18))                # x ring lobe width
    p["deco_up"] = float(rng.uniform(15, 45))
    p["deco_dirs"] = [(float(rng.uniform(0, 360)), float(rng.uniform(5, 60))) for _ in range(14)]
    p["n_deco"] = int(rng.integers(3, 8))
    colours = {k: jitter_colour(rng, v, 0.0 if plain else 0.08) for k, v in BASE.items()}
    if not plain and chance(rng, 0.15):
        colours["leaf"], colours["leaf2"] = colours["autumn"], colours["autumn2"]
        colours["leaf3"] = jitter_colour(rng, "#D9A443", 0.06)
    p["colours"] = colours
    if p["deco"] is None and not p["two_rings"]:
        p["top"] = True            # the third flat colour (light green top) when nothing else brings one
    return p


def _ring(shape, m, z, centre, depth, far):
    """Smallest radius at which every copy of a radial ring (copy k at k 360/m degrees, its own yaw in
    shape.yaw) reaches `depth` into the centre lobe. -> (radius, [Placed per copy]) or None."""
    radii = []
    for k in range(m):
        a = 2 * np.pi * k / m
        d = np.array([np.cos(a), np.sin(a), 0.0])
        rot = R(0, 0, np.degrees(a)) @ shape.yaw
        res = slide(shape, rot, d * far + np.array([0.0, 0.0, z]), -d, centre, depth, far)
        if res is None:
            return None
        radii.append(float(np.hypot(res[0][0], res[0][1])))
    rho = min(radii)
    bodies = []
    for k in range(m):
        a = 2 * np.pi * k / m
        rot = R(0, 0, np.degrees(a)) @ shape.yaw
        c = shape.centred(np.array([rho * np.cos(a), rho * np.sin(a), z]), rot)
        if not touches(c, centre, 0.5) or swallowed(c, centre):
            return None
        bodies.append(c)
    return rho, bodies


def _blueprint(p, budget, lv):
    H = p["H"]
    W = H * p["ratio"]
    bp = Blueprint(KIND, budget, p["colours"])
    count = [0]

    def room(k=1):
        return count[0] + k <= MAX_PARTS[budget]

    # centre lobe: the root, bottom on the ground
    wc = snap(p["centre_w"] * W, 0.005)
    hc = snap(min(wc * p["squash"], (0.72 if p["top"] else 0.92) * H), 0.005)
    cprim = _prim(lv["centre"], [wc, snap(0.94 * wc, 0.005), hc])
    cshape = Shape(cprim)
    centre = cshape.centred((0.0, 0.0, hc / 2), R(0, 0, p["yaws"][0]))
    bp.add(PartSpec("centre", "foliage", None, "leaf", cprim, attach="ground", world=centre.pose))
    count[0] += 1
    lobes = []   # (name, [Placed], width, copies, ring radius, ring z, Shape, phase) - deco hosts

    wl = p["lobe"] * wc
    far = W + wl
    if p["mode"] == "array":
        rings = [("a", p["m"], 1.0, p["raise"], "leaf2", p["phase"])]
        if p["two_rings"]:
            rings.append(("b", p["m_b"], p["lobe_b"], p["raise_b"], "leaf3", p["phase"] + 180.0 / p["m"]))
        for tag, m, scale, rise, colour, phase in rings:
            w = wl * scale
            res = None
            for attempt in range(8):   # every copy must reach the centre and the copies must stay apart:
                hl = snap(w * p["lobe_sq"], 0.005)   # shrink the lobe twice, then drop copies (>= 3)
                prim = _prim(lv["ring"], [snap(w, 0.005), snap(w, 0.005), hl])
                shape = Shape(prim)
                shape.yaw = R(0, 0, p["yaws"][1 if tag == "a" else 2])
                z = hl / 2 + rise * H + 0.004
                res = _ring(shape, m, z, centre, p["depth"] * w, far)
                if res is not None:
                    half = float(np.max(np.hypot(shape.mesh.verts[:, 0], shape.mesh.verts[:, 1])))
                    if half < 0.88 * res[0] * np.sin(np.pi / m):
                        break
                    fit = int(np.pi / np.arcsin(min(1.0, half / (0.88 * res[0]))))
                    if attempt >= 2 and 3 <= fit < m:
                        m = fit
                        res = None
                        continue
                res = None
                w *= 0.88
            if res is None:
                continue
            rho, bodies = res
            # bodies are in the ring's own frame (phase 0): turn them into the world for the deco checks
            world = R(0, 0, phase)
            bodies = [shape.at(world @ b.pose) for b in bodies]
            pre = T(rho, 0, z) @ shape.yaw @ T(0, 0, -hl / 2)
            bp.add(PartSpec(f"ring_{tag}", "foliage", "centre", colour, prim, attach="ring_sunk_in_centre",
                            pre=pre, arrays=[{"mode": "radial", "count": m, "axis": "z", "angle": 360}],
                            world=world))
            count[0] += 1
            lobes.append((f"ring_{tag}", bodies, w, m, rho, z, shape, phase))
    else:
        m = p["m"]
        placed = []
        for i in range(m):
            if not room(2):
                break
            w = wl * p["sizes"][i]
            hl = snap(w * p["lobe_sq"], 0.005)
            prim = _prim(lv["ring"], [snap(w, 0.005), snap(0.92 * w, 0.005), hl])
            shape = Shape(prim)
            a = np.radians(p["phase"] + (i + p["az_jit"][i]) * 360.0 / m)
            d = np.array([np.cos(a), np.sin(a), 0.0])
            z = hl / 2 + (p["raise"] + p["z_jit"][i]) * H * 0.5 + 0.004
            rot = R(0, 0, np.degrees(a) + p["yaws"][3 + i % 9])
            res = slide(shape, rot, d * far + np.array([0.0, 0.0, z]), -d, centre, p["depth"] * w, far,
                        others=[b for _, b, _ in placed], max_other=0.35 * w)
            if res is None:
                continue
            name = f"lobe_{i}"
            bp.add(PartSpec(name, "foliage", "centre", ("leaf2", "leaf3")[i % 2], prim, attach="loose_ring_sunk",
                            world=res[1].pose))
            count[0] += 1
            placed.append((name, res[1], w))
        lobes += [(n, [b], w, 1, None, None, None, None) for n, b, w in placed]

    if p["top"] and room():
        wt = snap(p["top_size"] * wc, 0.005)
        ht = snap(wt * p["squash"], 0.005)
        tprim = _prim(lv["top"], [wt, snap(0.95 * wt, 0.005), ht])
        tshape = Shape(tprim)
        ox, oy = p["top_off"]
        start = np.array([ox * wc, oy * wc, H + ht])
        res = slide(tshape, R(0, 0, p["yaws"][11]), start, (0.0, 0.0, -1.0), centre, 0.28 * ht,
                    start[2] - centre.centre[2])
        if res is not None:
            bp.add(PartSpec("top", "foliage", "centre", "leaf3", tprim, attach="on_centre_top", world=res[1].pose))
            count[0] += 1
            lobes.append(("top", [res[1]], wt, 1, None, None, None, None))

    if p["deco"] and lobes:
        _deco(p, lv, bp, lobes, centre, room, count)

    used = list(dict.fromkeys(bp.colours[q.colour].upper() for q in bp.parts))
    if len(used) < 3:       # a third green: recolour a lobe part whose colour another part shares
        cand = [q for q in bp.parts if q.role == "foliage" and q.parent is not None]
        free = [k for k in ("leaf3", "leaf2") if bp.colours[k].upper() not in used]
        if cand and free:
            hexes = [bp.colours[q.colour].upper() for q in bp.parts]
            shared = [q for q in cand if hexes.count(bp.colours[q.colour].upper()) > 1]
            (shared or cand)[-1].colour = free[0]
    return bp


def _deco_shape(lv, kind, size):
    if kind == "berry":
        return Shape(_prim(lv["deco"], [size, size, size]))
    return Shape({"type": "cyl", "segments": lv["fseg"], "size": [snap(1.4 * size, 0.005, 0.01)] * 2
                  + [snap(max(0.35 * size, 0.008), 0.002)]})


def _deco(p, lv, bp, lobes, centre, room, count):
    kind = p["deco"]
    colour = DECO_COLOURS[kind][p["deco_colour"]]
    every = [b for entry in lobes for b in entry[1]] + [centre]
    ring = next((e for e in lobes if e[0] == "ring_a"), None)
    if ring is not None and room():
        # one berry / flower per ring lobe: a radial array on the ring, copy 0 on copy 0's outer upper side
        name, bodies, w, m, rho, z, shape, phase = ring
        size = max(snap(p["deco_size"] * w, 0.005), 0.012)
        ds = _deco_shape(lv, kind, size)
        up = np.radians(p["deco_up"])
        d = np.array([np.cos(up), 0.0, np.sin(up)])
        host = shape.centred(np.array([rho, 0.0, z]), shape.yaw)        # copy 0 in the ring's own frame
        rot = aim(d) if kind == "flower" else R(0, 0, p["yaws"][10])
        start = host.centre + d * (w + size)
        res = slide(ds, rot, start, -d, host, (0.45 if kind == "berry" else 0.6) * ds.height, w + size)
        if res is not None:
            world = R(0, 0, phase)
            copy0 = ds.at(world @ res[1].pose)
            # it must show: not inside the centre lobe, another ring or a neighbour copy
            others = [b for b in every if b is not bodies[0]]
            if not any(penetration(copy0, b) > 0.1 * size for b in others):
                bp.add(PartSpec(f"{kind}s_a", kind, name, colour, ds.prim, attach="on_ring_lobe",
                                pre=res[1].pose, arrays=[{"mode": "radial", "count": m, "axis": "z", "angle": 360}],
                                world=world))
                count[0] += 1
                return
    # loose: berries / flowers on single lobes
    hosts = [e for e in lobes if e[3] == 1]
    if not hosts:
        return
    placed = 0
    deco_centres = []
    for j in range(2 * p["n_deco"]):
        if placed == p["n_deco"] or not room():
            break
        name, bodies, w = hosts[j % len(hosts)][:3]
        hb = bodies[0]
        az, el = p["deco_dirs"][j]
        outward = hb.centre[:2]
        if np.linalg.norm(outward) > 1e-6:
            az = float(np.degrees(np.arctan2(outward[1], outward[0]))) + (az % 120.0 - 60.0)
        a, e = np.radians(az), np.radians(el)
        d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        size = max(snap(p["deco_size"] * w, 0.005), 0.012)
        ds = _deco_shape(lv, kind, size)
        rot = aim(d) if kind == "flower" else R(0, 0, p["yaws"][j % 12])
        start = hb.centre + d * (w + size)
        others = [b for b in every if b is not hb]
        res = slide(ds, rot, start, -d, hb, (0.45 if kind == "berry" else 0.6) * ds.height, w + size,
                    others=others, max_other=0.1 * size)
        if res is None or any(np.linalg.norm(res[1].centre - c) < 2.0 * size for c in deco_centres):
            continue
        bp.add(PartSpec(f"{kind}_{placed}", kind, name, colour, ds.prim, attach="on_lobe", world=res[1].pose))
        every.append(res[1])
        deco_centres.append(res[1].centre)
        count[0] += 1
        placed += 1


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    """A bush that cannot be built is redrawn from the same stream: up to 4 draws, deterministic per seed."""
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
