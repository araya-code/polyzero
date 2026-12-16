"""dead_tree (nature): a bare, tapered trunk with 2-4 forking branches leaning 20-70 deg from the trunk, 0-2
sub-branches per branch at 20-70 deg from it, optional twigs, gaps between the limbs; optional broken top (a
hollowed stump end with a splinter), optional fused limb (a sub-branch grown back into the trunk, closing a gap)
and optional bracket fungus; 2-10 m tall.

Tree: trunk -> branch_i -> sub_i_j -> twig_i_j; trunk -> splinter, fungus_k; branch -> fused.
Everything is laid out in the trunk's frame and leaned with it.

Contact and flush: every limb starts on its parent's axis with its base disc inside the parent (disc radius under
the parent's apothem there), so its wall crosses the parent's wall; a fused limb ends on the trunk axis with its
end disc inside the trunk; the splinter stands in the wall of the hollowed top; fungus brackets are discs centred
on the trunk's surface. Limbs are cylinders at angles, so no wall shares a plane with another.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, feature_floor, fit_budget, jitter_colour, snap
from ..parts_nature_a import bend_about, lean_dir, limb_pose, unit

KIND = "dead_tree"
FAMILY = "nature"
BUDGETS = ("tiny", "small")
TAGS = ("tilted", "thin", "open_frame", "hierarchy")

BASE = {"bark": "#6E6259", "limb": "#7D7066", "twig": "#8F857A", "wood": "#CDB68C", "fungus": "#E08A3C",
        "moss": "#6E8A3A", "dark": "#4E443D"}

LEVELS = [
    {"tseg": 5, "lseg": 5, "tcuts": 0, "lcuts": 0},
    {"tseg": 6, "lseg": 5, "tcuts": 1, "lcuts": 0},
    {"tseg": 7, "lseg": 5, "tcuts": 1, "lcuts": 1},
    {"tseg": 8, "lseg": 6, "tcuts": 2, "lcuts": 1},
    {"tseg": 8, "lseg": 6, "tcuts": 3, "lcuts": 2},
    {"tseg": 10, "lseg": 7, "tcuts": 4, "lcuts": 2},
    {"tseg": 12, "lseg": 8, "tcuts": 5, "lcuts": 3},
    {"tseg": 12, "lseg": 8, "tcuts": 7, "lcuts": 4},
    {"tseg": 14, "lseg": 10, "tcuts": 9, "lcuts": 5},
    {"tseg": 16, "lseg": 12, "tcuts": 12, "lcuts": 7},
    {"tseg": 16, "lseg": 14, "tcuts": 16, "lcuts": 10},
]
START = {"tiny": 1, "small": 5}
MAX_PARTS = {"tiny": 12, "small": 24}


def _params(rng, budget, preset):
    p = {}
    plain = preset == "plain"
    p["H"] = snap(draw(rng, preset, 5.0, 2.0, 10.0))
    p["td"] = draw(rng, preset, 0.065, 0.05, 0.08)                   # trunk diameter / H
    p["broken"] = not plain and chance(rng, 0.4 if preset == "varied" else 0.5)
    p["ttaper"] = round(draw(rng, preset, 0.32, 0.25, 0.4), 3) if not p["broken"] else round(float(rng.uniform(0.6, 0.75)), 3)
    p["broken_h"] = float(rng.uniform(0.6, 0.8))
    lean_max = {"plain": 4.0, "varied": 10.0, "hard": 12.0}[preset]
    p["lean"] = float(rng.uniform(0, lean_max))
    p["lean_az"] = float(rng.uniform(0, 360))
    p["n_br"] = 3 if plain else int(rng.integers(2, 5 if budget == "small" else 4))
    p["heights"] = sorted(float(rng.uniform(0.4, 0.85)) for _ in range(4))
    p["leans"] = [float(rng.uniform(35, 50)) if plain else float(rng.uniform(20, 70)) for _ in range(4)]
    p["az0"] = float(rng.uniform(0, 360))
    p["az_jit"] = [float(rng.uniform(-20, 20)) if plain else float(rng.uniform(-35, 35)) for _ in range(4)]
    p["blen"] = [float(rng.uniform(0.4, 0.5)) if plain else float(rng.uniform(0.3, 0.6)) for _ in range(4)]
    p["bdia"] = [float(rng.uniform(0.55, 0.65)) for _ in range(4)]
    p["n_sub"] = [1 if plain else int(rng.integers(0, 3)) for _ in range(4)]
    p["sub_u"] = [[float(rng.uniform(0.45, 0.75)) for _ in range(2)] for _ in range(4)]
    p["sub_ang"] = [[float(rng.uniform(30, 45)) if plain else float(rng.uniform(20, 70)) for _ in range(2)]
                    for _ in range(4)]
    p["sub_roll"] = [[float(rng.uniform(-100, 100)) for _ in range(2)] for _ in range(4)]
    p["sub_len"] = [[float(rng.uniform(0.4, 0.6)) for _ in range(2)] for _ in range(4)]
    p["sub_dia"] = [[float(rng.uniform(0.45, 0.6)) for _ in range(2)] for _ in range(4)]
    p["twigs"] = budget == "small" and not plain
    p["twig_ang"] = [float(rng.uniform(25, 55)) for _ in range(8)]
    p["twig_roll"] = [float(rng.uniform(-120, 120)) for _ in range(8)]
    p["fused"] = preset == "hard" or (preset == "varied" and chance(rng, 0.35))
    p["fused_u"] = float(rng.uniform(0.5, 0.7))
    p["fused_up"] = float(rng.uniform(25, 45))
    p["fungus"] = int(rng.integers(1, 3)) if (preset == "hard" and chance(rng, 0.7)) or \
        (preset == "varied" and chance(rng, 0.2)) else 0
    p["fungus_z"] = [float(rng.uniform(0.12, 0.35)) for _ in range(2)]
    p["fungus_az"] = [float(rng.uniform(0, 360)) for _ in range(2)]
    p["splinter_az"] = float(rng.uniform(0, 360))
    p["splinter_tilt"] = float(rng.uniform(6, 16))
    colours = {k: jitter_colour(rng, v, 0.0 if plain else 0.1) for k, v in BASE.items()}
    if not plain and chance(rng, 0.3):
        colours["bark"], colours["limb"] = colours["dark"], colours["bark"]
    if p["fungus"] and chance(rng, 0.4):
        colours["fungus"] = colours["moss"]
    p["colours"] = colours
    return p


def _limb_details(lv, factor):
    d = [("taper", {"axis": "z", "factor": round(factor, 4)})]
    d += [("loopcut", {"axis": "z", "position": round((j + 1) / (lv["lcuts"] + 1), 4)}) for j in range(lv["lcuts"])]
    return d


def _blueprint(p, budget, lv):
    H = p["H"]
    diag = float(np.linalg.norm([0.9 * H, 0.9 * H, H]))
    f = feature_floor(diag)
    feat = f / 3.0
    bp = Blueprint(KIND, budget, p["colours"])
    lean = R(0, 0, p["lean_az"]) @ R(0, p["lean"], 0) @ R(0, 0, -p["lean_az"])
    lseg = lv["lseg"]

    def dmin(seg):
        return 2.5 * feat / np.sin(np.pi / seg)

    th = snap(H * (p["broken_h"] if p["broken"] else 1.0), 0.01)
    td = snap(max(p["td"] * H, 4 * dmin(lv["tseg"])), 0.005)
    tf = max(p["ttaper"], 2.5 * dmin(lv["tseg"]) / td)

    def r_at(z):
        return td / 2 * (1 + (tf - 1) * z / th)

    tdet = [("taper", {"axis": "z", "factor": round(tf, 4)})]
    tdet += [("loopcut", {"axis": "z", "position": round((j + 1) / (lv["tcuts"] + 1), 4)}) for j in range(lv["tcuts"])]
    if p["broken"]:
        rt = r_at(th)
        tdet.append(("extrude", {"faces": "top", "distance": -round(0.6 * rt, 4), "inset": round(0.5 * rt, 4)}))
    bp.add(PartSpec("trunk", "trunk", None, "bark", {"type": "cyl", "segments": lv["tseg"], "size": [td, td, th]},
                    attach="ground", details=tdet, world=lean))
    count = [1]

    def room(k=1):
        return count[0] + k <= MAX_PARTS[budget]

    def limb(name, parent, colour, base, direction, length, dia, factor, attach):
        dia = snap(max(dia, dmin(lseg)), 0.002)
        factor = max(factor, min(1.0, 1.2 * dmin(lseg) / dia))
        bp.add(PartSpec(name, "limb", parent, colour,
                        {"type": "cyl", "segments": lseg, "size": [dia, dia, snap(length, 0.01)]},
                        attach=attach, details=_limb_details(lv, factor)[(0 if factor < 0.999 else 1):],
                        world=lean @ limb_pose(base, direction, 0.0)))
        count[0] += 1
        return dia

    if p["broken"]:
        rt = r_at(th)
        hs = snap(max(2.2 * rt, 6 * feat), 0.01)
        ds = snap(max(0.4 * rt, dmin(3)), 0.005)
        a = np.radians(p["splinter_az"])
        base = np.array([0.72 * rt * np.cos(a), 0.72 * rt * np.sin(a), th - 0.3 * hs])
        d = lean_dir(p["splinter_tilt"], p["splinter_az"])
        bp.add(PartSpec("splinter", "broken_top", "trunk", "wood",
                        {"type": "cone", "segments": 3, "size": [ds, ds, hs]}, attach="in_broken_rim",
                        world=lean @ limb_pose(base, d, 0.0, spin=p["splinter_az"])))
        count[0] += 1

    branches = []
    for i in range(p["n_br"]):
        if not room():
            break
        z = p["heights"][i] * th * (0.95 if p["broken"] else 1.0)
        az = p["az0"] + i * 360.0 / p["n_br"] + p["az_jit"][i]
        d = lean_dir(p["leans"][i], az)
        L = p["blen"][i] * H * (1.0 - 0.35 * (z / th))
        rz = r_at(z)
        bdia = min(p["bdia"][i] * 2 * rz, 1.3 * rz * np.cos(np.pi / lv["tseg"]))
        base = np.array([0.0, 0.0, z])
        bdia = limb(f"branch_{i}", "trunk", "limb", base, d, L, bdia, 0.55, "trunk_axis_sunk")
        branches.append((f"branch_{i}", base, d, L, bdia))

    fused_done = False
    if p["fused"] and branches and room():
        # the most leaning branch that leaves room above it on the trunk
        cand = sorted(range(len(branches)), key=lambda k: (-np.degrees(np.arccos(branches[k][2][2])), k))
        for k in cand:
            name, base, d, L, bdia = branches[k]
            P = base + d * (p["fused_u"] * L)
            reach = float(np.hypot(P[0], P[1]))
            zq = P[2] + reach * np.tan(np.radians(p["fused_up"]))
            if reach < 0.12 * H or zq > 0.9 * th:
                continue
            Q = np.array([0.0, 0.0, zq])
            rp = bdia / 2 * (1 + (0.55 - 1) * p["fused_u"])
            fd = min(1.1 * rp, 1.4 * r_at(zq) * np.cos(np.pi / lv["tseg"]))
            if fd < dmin(lseg):
                continue
            limb("fused", name, "limb", P, Q - P, float(np.linalg.norm(Q - P)), fd, 0.999, "fused_into_trunk")
            fused_done = True
            break

    up = np.array([0.0, 0.0, 1.0])
    t_i = 0
    for i, (name, base, d, L, bdia) in enumerate(branches):
        for j in range(p["n_sub"][i]):
            if not room():
                break
            u = p["sub_u"][i][j]
            P = base + d * (u * L)
            rp = bdia / 2 * (1 + (0.55 - 1) * u)
            e1 = up - d * float(up @ d)
            e1 = unit(e1) if np.linalg.norm(e1) > 1e-6 else unit(np.cross(d, [1.0, 0.0, 0.0]))
            e2 = np.cross(d, e1)
            roll = np.radians(p["sub_roll"][i][j])
            sd = bend_about(d, p["sub_ang"][i][j], np.cos(roll) * e1 + np.sin(roll) * e2)
            if sd[2] < -0.25:
                sd = bend_about(d, p["sub_ang"][i][j], e1)
            sl = p["sub_len"][i][j] * L
            sdia = min(p["sub_dia"][i][j] * 2 * rp, 1.3 * rp * np.cos(np.pi / lseg))
            if sdia < dmin(lseg) or sl < 4 * sdia:
                continue
            sname = f"sub_{i}_{j}"
            sdia = limb(sname, name, "twig", P, sd, sl, sdia, 0.5, "branch_axis_sunk")
            if p["twigs"] and room() and t_i < 8:
                tu = 0.6
                TP = P + sd * (tu * sl)
                tr = sdia / 2 * (1 + (0.5 - 1) * tu)
                e1 = up - sd * float(up @ sd)
                e1 = unit(e1) if np.linalg.norm(e1) > 1e-6 else unit(np.cross(sd, [1.0, 0.0, 0.0]))
                e2 = np.cross(sd, e1)
                rl = np.radians(p["twig_roll"][t_i])
                td_ = bend_about(sd, p["twig_ang"][t_i], np.cos(rl) * e1 + np.sin(rl) * e2)
                tdia = 1.3 * tr * np.cos(np.pi / lseg)
                tl = 0.5 * sl
                if tdia >= dmin(lseg) and tl >= 4 * tdia:
                    limb(f"twig_{i}_{j}", sname, "twig", TP, td_, tl, tdia, 0.6, "sub_axis_sunk")
                t_i += 1

    for k in range(p["fungus"]):
        if not room():
            break
        z = p["fungus_z"][k] * th
        rz = r_at(z)
        a = np.radians(p["fungus_az"][k])
        dia = snap(max(2.2 * rz, 6 * feat), 0.005)
        h = snap(max(0.12 * dia, 3 * feat), 0.005)
        c = np.array([rz * np.cos(a), rz * np.sin(a), z])
        bp.add(PartSpec(f"fungus_{k}", "fungus", "trunk", "fungus",
                        {"type": "cyl", "segments": 7, "size": [dia, dia, h]}, attach="on_trunk_surface",
                        world=lean @ T(*c) @ T(0, 0, -h / 2)))
        count[0] += 1
    # three flat colours at least: recolour limbs (last first) until the palette has three
    keys = ["twig", "dark", "wood"]
    for s in reversed(bp.parts):
        used = list(dict.fromkeys(bp.colours[q.colour].upper() for q in bp.parts))
        if len(used) >= 3:
            break
        if s.role == "limb":
            for k in keys:
                if bp.colours[k].upper() not in used:
                    s.colour = k
                    break
    bp.fused = fused_done
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
