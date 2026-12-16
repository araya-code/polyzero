"""broadleaf_tree (nature): a tapered trunk splitting into 2-5 branches leaning 20-60 deg, a canopy of 3-10
icosphere clumps (one on each branch tip, the rest packed onto their neighbours), optional fruit or blossom on the
clumps; 3-15 m tall, round to tall-oval crown.

Tree: trunk -> branch_i -> clump_i -> clump_k (-> clump ...) -> fruit_j.
Crown: branch tips lie on an ellipsoid (semi-axes A, A, B) of the crown's centre; a clump of radius r sits on
each tip, so the crown is about (A + r) wide and (B + r) tall. Extra clumps start on the same ellipsoid between
the tip clumps (or on its top) and are pulled toward the nearest placed clump until the two overlap.

Flush rule: branches start on the trunk axis inside the trunk (their sides cross its wall and top); clumps are
icospheres (no flat face lies in another part's plane), each spun by its own yaw.
"""
import numpy as np

from ..grammar import (Blueprint, GenError, PartSpec, R, T, chance, draw, feature_floor, fit_budget, jitter_colour, snap,
                       snap_angle)
from ..parts_nature_a import IN_RADIUS, lean_dir, limb_pose

KIND = "broadleaf_tree"
FAMILY = "nature"
BUDGETS = ("small", "medium")
TAGS = ("tilted", "hierarchy")

BASE = {"bark": "#6B4A2F", "branch": "#7A5536", "leaf": "#3F7F3A", "leaf2": "#5C9C45", "leaf3": "#2E6431",
        "fruit": "#D2452F", "blossom": "#F4B6CB", "autumn": "#D98A2B", "autumn2": "#B85A24"}

LEVELS = [
    {"s2": 0.0, "tseg": 6, "bseg": 5, "tcuts": 0, "bcuts": 0},
    {"s2": 0.0, "tseg": 8, "bseg": 6, "tcuts": 1, "bcuts": 0},
    {"s2": 0.2, "tseg": 8, "bseg": 6, "tcuts": 1, "bcuts": 1},
    {"s2": 0.35, "tseg": 10, "bseg": 6, "tcuts": 2, "bcuts": 1},
    {"s2": 0.5, "tseg": 10, "bseg": 8, "tcuts": 2, "bcuts": 1},
    {"s2": 0.65, "tseg": 12, "bseg": 8, "tcuts": 3, "bcuts": 2},
    {"s2": 0.8, "tseg": 12, "bseg": 8, "tcuts": 4, "bcuts": 2},
    {"s2": 1.0, "tseg": 12, "bseg": 8, "tcuts": 4, "bcuts": 2},
    {"s2": 1.0, "tseg": 16, "bseg": 10, "tcuts": 6, "bcuts": 3},
    {"s2": 1.0, "tseg": 16, "bseg": 12, "tcuts": 8, "bcuts": 4},
]
START = {"small": 3, "medium": 7}
MAX_CLUMPS = {"small": 8, "medium": 10}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    p["H"] = snap(draw(rng, preset, 7.0, 3.0, 15.0))
    p["aspect"] = draw(rng, preset, 1.0, 0.8, 1.6, 0.08)          # crown height / width
    p["crown"] = draw(rng, preset, 0.65, 0.55, 0.75)                # crown height / tree height
    p["trunk_d"] = draw(rng, preset, 0.07, 0.05, 0.09)             # x H
    p["taper"] = round(draw(rng, preset, 0.72, 0.55, 0.85), 2)
    p["n_br"] = int(rng.integers(3, 5)) if plain else int(rng.integers(2, 6))
    lo = max(p["n_br"], 3)
    p["n_cl"] = int(rng.integers(max(lo, 5), 7)) if plain else int(rng.integers(lo, MAX_CLUMPS[budget] + 1))
    p["leans"] = [float(rng.uniform(30, 40)) if plain else float(rng.uniform(20, 60)) for _ in range(5)]
    p["az_jit"] = [float(rng.uniform(-12, 12)) if plain else float(rng.uniform(-25, 25)) for _ in range(5)]
    p["reach"] = [float(rng.uniform(0.9, 1.0)) if plain else float(rng.uniform(0.8, 1.0)) for _ in range(5)]
    p["phase"] = float(rng.uniform(0, 360))
    p["fork"] = draw(rng, preset, 0.75, 0.6, 0.9)
    p["sizes"] = [float(rng.uniform(0.9, 1.1)) if plain else float(rng.uniform(0.75, 1.2)) for _ in range(10)]
    p["squash"] = [float(rng.uniform(0.85, 0.95)) if plain else float(rng.uniform(0.75, 1.0)) for _ in range(10)]
    p["yaws"] = [snap_angle(float(rng.uniform(0, 360))) for _ in range(10)]
    p["extra_el"] = [float(rng.uniform(15, 70)) for _ in range(10)]
    p["extra_az"] = [float(rng.uniform(-15, 15)) for _ in range(10)]
    p["top"] = chance(rng, 0.7)
    p["lean"] = (preset == "hard" and chance(rng, 0.5)) or (preset == "varied" and chance(rng, 0.2))
    p["lean_deg"] = float(rng.uniform(4, 9))
    p["lean_az"] = float(rng.uniform(0, 360))
    deco = preset == "hard" or (preset == "varied" and chance(rng, 0.3))
    p["deco"] = ("fruit" if chance(rng, 0.6) else "blossom") if deco else None
    p["n_deco"] = int(rng.integers(2, 4))
    p["deco_dirs"] = [(float(rng.uniform(0, 360)), float(rng.uniform(-35, 15))) for _ in range(3)]
    p["deco_host"] = [int(rng.integers(0, 100)) for _ in range(3)]
    colours = {k: jitter_colour(rng, v, 0.0 if plain else 0.1) for k, v in BASE.items()}
    if not plain and chance(rng, 0.2):     # autumn crown
        colours["leaf"], colours["leaf2"], colours["leaf3"] = colours["autumn"], colours["autumn2"], colours["leaf"]
    if not plain and chance(rng, 0.4):
        colours["branch"] = colours["bark"]
    p["three_leaf"] = not plain and chance(rng, 0.5)
    p["colours"] = colours
    return p


def _tip_length(F, d, C, S):
    """Distance along d from F (inside the ellipsoid) to the ellipsoid (centre C, semi-axes S)."""
    pp, q = (F - C) / S, d / S
    a, b, c = q @ q, pp @ q, pp @ pp - 1.0
    return float((-b + np.sqrt(max(b * b - a * c, 0.0))) / a)


def _blueprint(p, budget, lv):
    H = p["H"]
    Hc = p["crown"] * H
    W = min(Hc / p["aspect"], 1.1 * H)
    n_br, n_cl = p["n_br"], p["n_cl"]
    k = 0.5 if n_cl <= 4 else 0.44 if n_cl <= 6 else 0.38
    r0 = k * W / 2
    A, B = W / 2 - r0, max(Hc / 2 - r0, 0.15 * Hc)
    zc = H - Hc / 2
    C = np.array([0.0, 0.0, zc])
    S = np.array([A, A, B])
    zf = zc - p["fork"] * B
    diag = float(np.linalg.norm([W, W, H]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])

    td = snap(max(p["trunk_d"] * H, 6 * f), 0.005)
    top_d = td * p["taper"]
    lean = np.eye(4)
    if p["lean"]:
        lean = R(0, 0, p["lean_az"]) @ R(0, p["lean_deg"], 0) @ R(0, 0, -p["lean_az"])
    th = snap(zf + 0.3 * top_d, 0.01)
    tdet = [("taper", {"axis": "z", "factor": p["taper"]})]
    tdet += [("loopcut", {"axis": "z", "position": round((j + 1) / (lv["tcuts"] + 1), 4)}) for j in range(lv["tcuts"])]
    bp.add(PartSpec("trunk", "trunk", None, "bark", {"type": "cyl", "segments": lv["tseg"], "size": [td, td, th]},
                    attach="ground", details=tdet, world=lean))
    F = (lean @ np.array([0.0, 0.0, zf, 1.0]))[:3]
    C = (lean @ np.array([*C, 1.0]))[:3]

    # branches and the tip clumps
    clumps = []        # (name, centre, radius, squash)
    rad = [snap(r0 * p["sizes"][i], 0.005) for i in range(n_cl)]
    order = sorted(range(n_cl), key=lambda i: (-rad[i], i))
    s2 = order[:int(round(lv["s2"] * n_cl))]
    bd = snap(max(0.62 * top_d, 4 * f), 0.005)
    for i in range(n_br):
        az = p["phase"] + i * 360.0 / n_br + p["az_jit"][i]
        d = lean_dir(p["leans"][i], az)
        r = rad[i]
        # the branch must show between the trunk and its clump: at least 40 % of it outside both
        L = max(_tip_length(F, d, C, S) * p["reach"][i], (0.75 * r + 0.5 * top_d) / 0.6)
        sink = 0.45 * top_d
        bdet = [("taper", {"axis": "z", "factor": round(max(0.55, 4 * f / bd), 4)})]
        bdet += [("loopcut", {"axis": "z", "position": round((j + 1) / (lv["bcuts"] + 1), 4)})
                 for j in range(lv["bcuts"])]
        bp.add(PartSpec(f"branch_{i}", "branch", "trunk", "branch",
                        {"type": "cyl", "segments": lv["bseg"], "size": [bd, bd, snap(L + sink, 0.01)]},
                        attach="trunk_top_sunk", details=bdet, world=limb_pose(F, d, sink)))
        tip = F + d * L
        centre = tip + d * 0.25 * r
        clumps.append((f"clump_{i}", centre, r, p["squash"][i], f"branch_{i}"))

    # extra clumps: start on the tip ellipsoid between the tip clumps (or on its top), pulled onto a neighbour
    for j in range(n_cl - n_br):
        i = n_br + j
        if j == 0 and p["top"]:
            target = C + np.array([0.0, 0.0, B * 0.95])
        else:
            az = np.radians(p["phase"] + (j + 0.5) * 360.0 / n_br + p["extra_az"][j])
            el = np.radians(p["extra_el"][j])
            target = C + np.array([A * np.cos(el) * np.cos(az), A * np.cos(el) * np.sin(az), B * np.sin(el)])
        r = rad[i]
        host = min(range(len(clumps)), key=lambda h: (float(np.linalg.norm(clumps[h][1] - target)), h))
        hname, hc, hr, hsq, _ = clumps[host]
        sub_in = IN_RADIUS[2 if i in s2 else 1]
        host_in = IN_RADIUS[2 if int(hname.split("_")[1]) in s2 else 1]
        reach = 0.82 * (sub_in * r * min(1.0, p["squash"][i]) + host_in * hr * min(1.0, hsq))
        v = target - hc
        dist = float(np.linalg.norm(v))
        floor = abs(hr - r) + 0.25 * min(hr, r)
        if dist > reach:
            target = hc + v / dist * reach
        elif dist < floor:
            target = hc + (v / dist if dist > 1e-9 else np.array([0.0, 0.0, 1.0])) * floor
        clumps.append((f"clump_{i}", target, r, p["squash"][i], hname))

    for idx, (name, centre, r, sq, parent) in enumerate(clumps):
        h = snap(2 * r * sq, 0.005)
        leaf = ("leaf", "leaf2", "leaf3")[idx % (3 if p["three_leaf"] else 2)]
        bp.add(PartSpec(name, "foliage", parent, leaf,
                        {"type": "icosphere", "subdiv": 2 if idx in s2 else 1, "size": [2 * r, 2 * r, h]},
                        attach="branch_tip" if parent.startswith("branch") else "overlap_clump",
                        world=T(*centre) @ R(0, 0, p["yaws"][idx]) @ T(0, 0, -h / 2)))

    if p["deco"]:
        n = min(p["n_deco"], len(clumps))
        placed = 0
        deco_at = []
        for j in range(3 * n):
            if placed == n:
                break
            name, centre, r, sq, _ = clumps[(p["deco_host"][j % 3] + j) % len(clumps)]
            az, el = p["deco_dirs"][j % 3]
            az += 37.0 * (j // 3)
            outward = centre[:2] - C[:2]
            if np.linalg.norm(outward) > 1e-6:
                az = float(np.degrees(np.arctan2(outward[1], outward[0]))) + (az % 90.0 - 45.0)
            e = np.radians(el)
            dvec = np.array([np.cos(e) * np.cos(np.radians(az)), np.cos(e) * np.sin(np.radians(az)), np.sin(e)])
            rf = snap(max(0.14 * r, 4 * f), 0.005)
            half = np.array([r, r, r * sq])
            # on the clump's surface (ellipsoid at the mean of its in- and circum-radius)
            surf = centre + dvec * (0.95 * float(1.0 / np.linalg.norm(dvec / half)))
            prim = ({"type": "icosphere", "subdiv": 1, "size": [2 * rf, 2 * rf, 2 * rf]} if p["deco"] == "fruit"
                    else {"type": "cyl", "segments": 5, "size": [2.4 * rf, 2.4 * rf, snap(0.8 * rf, 0.005)]})
            hgt = prim["size"][2]
            # it must show: never inside (or touching) another clump
            if any(float(np.linalg.norm(surf - c2)) < r2 + 1.3 * rf for n2, c2, r2, _, _ in clumps if n2 != name):
                continue
            if any(float(np.linalg.norm(surf - q)) < 2.8 * rf for q in deco_at):
                continue          # two decos never overlap (flush caps, a hidden copy)
            deco_at.append(surf)
            bp.add(PartSpec(f"{p['deco']}_{placed}", p["deco"], name, p["deco"], prim, attach="on_clump",
                            world=T(*surf) @ T(0, 0, -hgt / 2)))
            placed += 1
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    """A tree that cannot be built is redrawn from the same stream: up to 4 draws, deterministic per seed."""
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
