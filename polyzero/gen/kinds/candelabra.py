"""candelabra (medieval_fantasy): a floor (1-1.8 m) or table (0.3-0.7 m) candle stand. Tapered round base
(optionally on a plinth), a thin stem with 1-3 knots (a linear array along z), a collar per tier from which 2-8
round arms radiate (radial array), optional risers turning the arms up (an L), a cup on each arm end (tapered, its
top recessed), a candle in each cup and a flame on each candle (radial arrays all the way down the chain); one or
two tiers (the upper one shorter and staggered by half a step); an optional central cup + candle + flame on top
of the stem, otherwise a finial.

Tree: [plinth ->] base -> stem -> knots; stem -> collar_i -> arms_i -> risers_i -> cups_i -> candles_i -> flames_i;
stem -> top_cup -> top_candle -> top_flame | finial.
Flush rule: every stacked piece is either face-to-face with opposite normals (candle on the cup floor) or sunk
(stem in base, collar and knots around the stem, arms in the collar, risers in the arm ends, cups on the risers,
flames in the candle tops); arm copies start outside each other's reach (no overlap inside the collar).
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, apothem, chance, draw, draw_int, feature_floor, fit_budget, snap
from ..parts_medieval_a import cuts, fit, palette

KIND = "candelabra"
FAMILY = "medieval_fantasy"
BUDGETS = ("tiny", "small")
TAGS = ("array", "thin", "axisym", "hierarchy")

BASE = {"metal": "#B08D57", "metal2": "#8A6E3F", "candle": "#F2EAD3", "flame": "#FFB830", "dark": "#3A3F4B",
        "red": "#A8322D"}
METALS = ("#B08D57", "#3A3F4B", "#A7ADB5", "#C9A227", "#6E5A3C")

# seg: round prims of the arm chain; base_seg; arm_seg (rod sections); pocket: cups recessed; cuts: stem loopcuts
LEVELS = [
    {"seg": 4, "base_seg": 8, "arm_seg": 4, "pocket": False, "cuts": 0, "knot": (4, 3), "bevel": False},
    {"seg": 4, "base_seg": 8, "arm_seg": 4, "pocket": False, "cuts": 0, "knot": (8, 4), "bevel": True},
    {"seg": 8, "base_seg": 8, "arm_seg": 4, "pocket": False, "cuts": 0, "knot": (8, 4), "bevel": True},
    {"seg": 8, "base_seg": 12, "arm_seg": 8, "pocket": True, "cuts": 1, "knot": (8, 4), "bevel": True},
    {"seg": 8, "base_seg": 16, "arm_seg": 8, "pocket": True, "cuts": 2, "knot": (8, 6), "bevel": True},
    {"seg": 12, "base_seg": 16, "arm_seg": 8, "pocket": True, "cuts": 3, "knot": (12, 6), "bevel": True},
    {"seg": 16, "base_seg": 16, "arm_seg": 12, "pocket": True, "cuts": 4, "knot": (16, 8), "bevel": True},
]
START = {"tiny": 1, "small": 3}


def _params(rng, budget, preset):
    p = {}
    p["floor"] = chance(rng, 0.5)
    p["H"] = snap(draw(rng, preset, 1.4, 1.0, 1.8) if p["floor"] else draw(rng, preset, 0.5, 0.3, 0.7))
    p["tiers"] = 1 if budget == "tiny" or preset == "plain" else int(rng.integers(1, 3))
    lo, hi = (2, 6) if budget == "tiny" else (3, 8)
    if preset == "plain":
        p["n"] = 4 if budget == "tiny" else 6
    elif preset == "hard" and chance(rng, 0.7):
        p["n"] = 4 if (budget == "tiny" or chance(rng, 0.5)) else 8    # 4 / 8 arms: the orbit views repeat
    else:
        p["n"] = int(rng.integers(lo, hi + 1))
    if p["tiers"] == 2:
        p["n"] = min(p["n"], 6)
    p["reach"] = draw(rng, preset, 0.3, 0.2, 0.38)          # arm radius / H
    p["stem"] = draw(rng, preset, 0.035, 0.025, 0.045)       # stem diameter / H
    p["arm"] = draw(rng, preset, 0.022, 0.012, 0.028)        # arm rod diameter / H
    if preset == "hard":
        p["arm"] = float(rng.uniform(0.011, 0.017))           # thin rods
    p["base_d"] = draw(rng, preset, 0.36, 0.26, 0.45)        # base diameter / H (floor stands: of at most 1.4 m)
    p["knots"] = draw_int(rng, preset, 2, 1, 3)
    p["risers"] = True if preset == "plain" else chance(rng, 0.65)
    p["riser_h"] = draw(rng, preset, 0.1, 0.06, 0.16)
    p["arm_z"] = draw(rng, preset, 0.78, 0.7, 0.84)          # first tier height / H
    p["centre"] = True if preset == "plain" else chance(rng, 0.7)
    p["plinth"] = chance(rng, 0.5 if p["floor"] else 0.3)
    if budget == "tiny" and p["centre"] and p["risers"]:
        p["plinth"] = False                                   # 13 parts would pass the tiny cap of 12
    p["candle_h"] = draw(rng, preset, 0.12, 0.08, 0.18)
    p["knot_style"] = "sphere" if preset == "plain" else str(rng.choice(["sphere", "ring"]))
    c = palette(rng, BASE, preset, 0.1)
    if preset != "plain":
        c["metal"] = palette(rng, {"m": str(rng.choice(METALS))}, preset, 0.06)["m"]
        c["metal2"] = c["metal"] if chance(rng, 0.6) else c["metal2"]
    else:
        c["metal2"] = c["metal"]
    if preset == "hard" and chance(rng, 0.4):
        c["candle"] = palette(rng, {"r": BASE["red"]}, preset, 0.08)["r"]
    if c["candle"] in (c["metal"], c["flame"]):
        c["candle"] = BASE["candle"]
    p["colours"] = c
    return p


def _cup(lv, f, dcup, hcup, taper):
    """Cup details: tapered (wider top), its top recessed at the detailed levels. -> (details, floor height)."""
    cdet = [("taper", {"axis": "z", "factor": taper})]
    floor = hcup
    if lv["pocket"]:
        depth = round(0.45 * hcup, 4)
        cdet.append(("extrude", {"faces": "top", "distance": -depth, "inset": round(max(f, 0.12 * dcup), 4)}))
        floor = hcup - depth
    return cdet, floor


def _blueprint(p, budget, lv):
    H, n = p["H"], p["n"]
    R_ = snap(p["reach"] * H, 0.005)
    diag = float(np.linalg.norm([2 * R_, 2 * R_, H]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])
    seg = lv["seg"]

    # base (+ plinth) -------------------------------------------------------------------------------------------
    Db = snap(p["base_d"] * min(H, 1.4) * (1.0 if p["floor"] else 1.3), 0.005)
    ds = snap(max(p["stem"] * H, 3 * f), 0.002)
    hb = snap(0.07 * H + 0.02, 0.005)
    z0 = 0.0
    if p["plinth"]:
        hp = snap(max(0.025 * H, 2 * f), 0.005)
        Dp = snap(1.25 * Db, 0.005)
        pd = []
        w = fit(max(f, 0.25 * hp), hp, f)
        if lv["bevel"] and w:
            pd.append(("bevel", {"edges": "top_ring", "width": w, "segments": 1}))
        bp.add(PartSpec("plinth", "base", None, "metal2",
                        {"type": "cyl", "segments": lv["base_seg"], "size": [Dp, Dp, hp]},
                        attach="ground", details=pd, world=np.eye(4)))
        z0 = hp
    factor = round(max(0.3, min(0.6, 2.4 * ds / Db)), 4)
    bdet = [("taper", {"axis": "z", "factor": factor})]
    if lv["bevel"]:
        bdet.append(("bevel", {"edges": "top_ring", "width": round(max(f, 0.18 * factor * Db), 4), "segments": 2}))
    bp.add(PartSpec("base", "base", "plinth" if p["plinth"] else None, "metal",
                    {"type": "cyl", "segments": lv["base_seg"], "size": [Db, Db, hb]},
                    attach="stack_on_top" if p["plinth"] else "ground", details=bdet, world=T(0, 0, z0)))

    # stem + knots -----------------------------------------------------------------------------------------------
    za = snap(p["arm_z"] * H, 0.005)                # first tier arm axis height
    tiers = p["tiers"]
    za2 = snap(za + 0.11 * H, 0.005) if tiers == 2 else za
    top = snap(za2 + 0.06 * H, 0.005)
    sink = 0.3 * hb
    stem_seg = 8 if seg >= 8 else 6
    bp.add(PartSpec("stem", "stem", "base", "metal",
                    {"type": "cyl", "segments": stem_seg, "size": [ds, ds, top - z0 - hb + sink]},
                    attach="sunk_in_base", details=cuts("z", lv["cuts"]), world=T(0, 0, z0 + hb - sink)))
    k = p["knots"]
    dk = snap(2.6 * ds, 0.002)
    hk = snap(dk * (0.8 if p["knot_style"] == "sphere" else 0.45), 0.002)
    zk0, zk1 = z0 + hb + 0.12 * (za - z0 - hb), z0 + hb + 0.62 * (za - z0 - hb)
    ks, kr = lv["knot"]
    kprim = ({"type": "uvsphere", "segments": max(ks, 4), "rings": max(kr, 3), "size": [dk, dk, hk]}
             if p["knot_style"] == "sphere" else
             {"type": "torus", "segments": max(ks, 4), "minor_segments": 4, "thickness": 0.4, "size": [dk, dk, hk]})
    if k > 1:
        bp.add(PartSpec("knots", "knot", "stem", "metal2", kprim, attach="around_stem", pre=T(0, 0, zk0),
                        arrays=[{"mode": "linear", "count": k, "offset": [0.0, 0.0, round((zk1 - zk0) / (k - 1), 4)]}],
                        world=np.eye(4)))
    else:
        bp.add(PartSpec("knots", "knot", "stem", "metal2", kprim, attach="around_stem",
                        world=T(0, 0, 0.5 * (zk0 + zk1))))

    # tiers ---------------------------------------------------------------------------------------------------------
    ta = snap(max(p["arm"] * H, 2.5 * f), 0.001)
    cs = 8 if lv["knot"][0] < 12 else 16
    dcol = snap(max(3.0 * ds, 2.3 * ta / (np.tan(np.pi / max(n, 3)) * np.cos(np.pi / cs)) + 0.5 * ds), 0.002)
    radial = [{"mode": "radial", "count": n, "axis": "z", "angle": 360}]
    for i in range(tiers):
        z = za if i == 0 else za2
        Ri = R_ if i == 0 else snap(0.62 * R_, 0.005)
        rot = R(0, 0, 0.0 if i == 0 else 180.0 / n)
        hc_ = snap(1.5 * ta, 0.002)
        w = fit(max(f, 0.15 * hc_), hc_, f)
        bp.add(PartSpec(f"collar_{i}", "collar", "stem", "metal2",
                        {"type": "cyl", "segments": cs, "size": [dcol, dcol, hc_]}, attach="around_stem",
                        details=[("bevel", {"edges": "all", "width": w, "segments": 1})] if lv["bevel"] and w else [],
                        world=T(0, 0, z - hc_ / 2)))
        r0 = 0.55 * apothem(dcol / 2, cs)
        dr = snap(max(1.35 * ta, ta + 0.006, 2.5 * f), 0.001)  # riser sides >= 3 mm off the arm's sides (flush rule)
        La = Ri - r0
        bp.add(PartSpec(f"arms_{i}", "arm", f"collar_{i}", "metal",
                        {"type": "cyl", "segments": lv["arm_seg"], "size": [ta, ta, La]}, attach="sunk_in_collar",
                        pre=T(r0, 0, z) @ R(0, 90, 0), arrays=list(radial), world=rot))
        zc = z + 0.5 * ta
        parent = f"arms_{i}"
        if p["risers"]:
            hr = snap(p["riser_h"] * H * (1.0 if i == 0 else 0.7), 0.005)
            bp.add(PartSpec(f"risers_{i}", "arm", parent, "metal",
                            {"type": "cyl", "segments": stem_seg if seg >= 8 else 4, "size": [dr, dr, hr + 0.5 * ta]},
                            attach="sunk_in_arm_end", pre=T(Ri, 0, z), arrays=list(radial), world=rot))
            zc = z + hr + 0.5 * ta
            parent = f"risers_{i}"
        gap = 2 * Ri * np.sin(np.pi / n)                    # centre distance of neighbouring cups
        dcup = snap(min(max(3.2 * ta, 0.045 * H), 0.8 * gap / 1.35), 0.002)
        dcup = max(dcup, snap(dr + 0.008, 0.002))
        hcup = snap(0.6 * dcup, 0.002)
        csink = 0.25 * hcup if p["risers"] else 0.5 * ta
        cdet, floor = _cup(lv, f, dcup, hcup, 1.35)
        bp.add(PartSpec(f"cups_{i}", "cup", parent, "metal2", {"type": "cyl", "segments": seg, "size": [dcup, dcup, hcup]},
                        attach="sunk_on_end", pre=T(Ri, 0, zc - csink), details=cdet, arrays=list(radial), world=rot))
        dkc = snap(0.55 * dcup, 0.002)
        hkc = snap(p["candle_h"] * H * (1.0 if p["floor"] else 1.3) * (1.0 if i == 0 else 0.85), 0.005)
        zk = zc - csink + floor - (0.0 if lv["pocket"] else 0.3 * hcup)
        bp.add(PartSpec(f"candles_{i}", "candle", f"cups_{i}", "candle",
                        {"type": "cyl", "segments": seg, "size": [dkc, dkc, hkc]}, attach="in_cup", pre=T(Ri, 0, zk),
                        arrays=list(radial), world=rot))
        dfl = snap(max(0.55 * dkc, 2.5 * f), 0.002)
        hfl = snap(1.6 * dfl, 0.002)
        bp.add(PartSpec(f"flames_{i}", "flame", f"candles_{i}", "flame",
                        {"type": "cone", "segments": max(4, seg // 2), "size": [dfl, dfl, hfl]}, attach="wick",
                        pre=T(Ri, 0, zk + hkc - 0.2 * hfl), arrays=list(radial), world=rot))

    # top of the stem: central cup + candle + flame, or a finial ----------------------------------------------------
    if p["centre"]:
        dcup = snap(max(3.6 * ds, 0.05 * H), 0.002)
        hcup = snap(0.55 * dcup, 0.002)
        cdet, floor = _cup(lv, f, dcup, hcup, 1.3)
        zt = top - 0.3 * hcup
        bp.add(PartSpec("top_cup", "cup", "stem", "metal2", {"type": "cyl", "segments": seg, "size": [dcup, dcup, hcup]},
                        attach="sunk_on_end", details=cdet, world=T(0, 0, zt)))
        dkc = snap(0.55 * dcup, 0.002)
        hkc = snap(p["candle_h"] * H * (1.25 if p["floor"] else 1.6), 0.005)
        zk = zt + floor - (0.0 if lv["pocket"] else 0.3 * hcup)
        bp.add(PartSpec("top_candle", "candle", "top_cup", "candle",
                        {"type": "cyl", "segments": seg, "size": [dkc, dkc, hkc]}, attach="in_cup", world=T(0, 0, zk)))
        dfl = snap(max(0.55 * dkc, 2.5 * f), 0.002)
        hfl = snap(1.6 * dfl, 0.002)
        bp.add(PartSpec("top_flame", "flame", "top_candle", "flame",
                        {"type": "cone", "segments": max(4, seg // 2), "size": [dfl, dfl, hfl]}, attach="wick",
                        world=T(0, 0, zk + hkc - 0.2 * hfl)))
    else:
        df = snap(2.2 * ds, 0.002)
        hf = snap(3.0 * ds, 0.002)
        bp.add(PartSpec("finial", "finial", "stem", "metal2",
                        {"type": "cone", "segments": max(4, seg), "size": [df, df, hf]},
                        attach="sunk_on_end", world=T(0, 0, top - 0.25 * hf)))
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
