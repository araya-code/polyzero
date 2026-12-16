"""market_stall (buildings_structures): a counter between 2-4 posts, a sloped (15-35 deg) striped cloth canopy resting on
two tilted beams, a front valance, and goods (crates, baskets with fruit, sacks) on the counter. 1.5-4 m wide.
The stall faces -y; the canopy rises towards +y.

Tree: posts_f -> side_rails -> (posts_b | back_wall) -> beam_b; posts_f -> beam_f -> stripes_a -> stripes_b, flaps;
      posts_f -> counter -> counter_top -> (planks, crates, baskets -> fruit, sacks).
Flush rules: the beams are tilted with the canopy (their top plane is the canopy's bottom plane: stacked contact);
the beams are 10 cm longer than the posts are apart (their end faces are not in the posts' outer planes); the counter
body is 4 cm behind the posts' front plane and 6 cm above the ground; stripes b are 1 cm thinner than stripes a.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, jitter_colour, snap
from ..parts_buildings_a import bevel, finish, loopcuts, nudge, pick

KIND = "market_stall"
FAMILY = "buildings_structures"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "thin", "open_frame", "hierarchy")

CLOTH_A = ["#C0392B", "#2E6F95", "#3E8E5A", "#D9A441", "#8E4A9A"]
CLOTH_B = ["#EFE8D8", "#F2E3B3", "#E8EEF0"]
WOOD = ["#8A6A47", "#7A5A3A", "#9C7A52", "#6E5538"]
COUNTER = ["#B79B73", "#A88960", "#C2A57C"]
GOODS_A = ["#B58A4A", "#9C8F6B", "#C9A66B"]
GOODS_B = ["#C0392B", "#E0A526", "#6FA03C", "#D2691E"]

# level of detail: post loopcuts/bevel, stripes (total) and their bevel, flaps, basket segments, fruit rings,
# crate bevel, counter cuts, planks on the counter front
LEVELS = [
    {"pc": 0, "pb": 0, "ns": 4, "sb": 0, "nf": 4, "bs": 8, "fr": 4, "cb": 0, "cc": 0, "np": 4},
    {"pc": 1, "pb": 0, "ns": 6, "sb": 0, "nf": 6, "bs": 8, "fr": 4, "cb": 0, "cc": 1, "np": 6},
    {"pc": 2, "pb": 0, "ns": 6, "sb": 0, "nf": 8, "bs": 8, "fr": 5, "cb": 1, "cc": 2, "np": 8},
    {"pc": 3, "pb": 1, "ns": 8, "sb": 0, "nf": 10, "bs": 12, "fr": 6, "cb": 1, "cc": 3, "np": 10},
    {"pc": 4, "pb": 1, "ns": 8, "sb": 1, "nf": 12, "bs": 12, "fr": 6, "cb": 1, "cc": 4, "np": 12},
    {"pc": 5, "pb": 1, "ns": 10, "sb": 1, "nf": 14, "bs": 12, "fr": 8, "cb": 2, "cc": 5, "np": 14},
    {"pc": 6, "pb": 1, "ns": 12, "sb": 1, "nf": 16, "bs": 16, "fr": 8, "cb": 2, "cc": 6, "np": 16},
    {"pc": 8, "pb": 2, "ns": 12, "sb": 2, "nf": 18, "bs": 16, "fr": 10, "cb": 2, "cc": 8, "np": 20},
    {"pc": 10, "pb": 2, "ns": 14, "sb": 2, "nf": 20, "bs": 16, "fr": 10, "cb": 3, "cc": 10, "np": 24},
    {"pc": 12, "pb": 2, "ns": 16, "sb": 3, "nf": 24, "bs": 16, "fr": 12, "cb": 3, "cc": 12, "np": 28},
]
START = {"small": 1, "medium": 6}


def _params(rng, budget, preset):
    p = {}
    plain, hard = preset == "plain", preset == "hard"
    p["W"] = snap(draw(rng, preset, 2.6, 1.6, 3.9))
    p["Dr"] = draw(rng, preset, 0.5, 0.4, 0.65)                       # depth / width
    p["hc"] = snap(draw(rng, preset, 0.92, 0.82, 1.02), 0.01)         # counter height
    p["Hb"] = snap(draw(rng, preset, 2.5, 2.25, 2.8), 0.01)           # back post height
    p["alpha"] = snap(draw(rng, preset, 24.0, 15.0, 34.0), 0.5)       # canopy tilt
    p["ov"] = snap(draw(rng, preset, 0.28, 0.18, 0.4), 0.01)          # canopy overhang along the slope
    p["wall"] = False if (plain or hard) else chance(rng, 0.2)         # 2 posts + back wall instead of 4 posts
    p["crates"] = draw_int(rng, preset, 3, 2, 4)
    p["baskets"] = draw_int(rng, preset, 3, 2, 4)
    p["sacks"] = draw_int(rng, preset, 2, 0 if not plain else 2, 3)
    p["stack"] = False if plain else chance(rng, 0.5)                   # a second layer of crates
    j = 0.0 if plain else 0.07
    c = {"cloth_a": jitter_colour(rng, pick(rng, CLOTH_A), j), "cloth_b": jitter_colour(rng, pick(rng, CLOTH_B), j),
         "wood": jitter_colour(rng, pick(rng, WOOD), j), "counter": jitter_colour(rng, pick(rng, COUNTER), j),
         "goods_a": jitter_colour(rng, pick(rng, GOODS_A), j), "goods_b": jitter_colour(rng, pick(rng, GOODS_B), j)}
    p["colours"] = c
    return p


def _row(bp, name, role, parent, colour, prim, x0, y0, z0, count, pitch, details=None, extra_arrays=None, attach="on_counter"):
    """A row of identical items along x starting at (x0, y0, z0) (prim origin = bottom centre)."""
    arrays = list(extra_arrays or [])
    if count > 1:
        arrays.append({"mode": "linear", "count": count, "offset": [round(pitch, 4), 0.0, 0.0]})
    if arrays:
        bp.add(PartSpec(name, role, parent, colour, prim, attach=attach, details=list(details or []), pre=T(x0, y0, z0),
                        arrays=arrays, world=np.eye(4)))
    else:
        bp.add(PartSpec(name, role, parent, colour, prim, attach=attach, details=list(details or []), world=T(x0, y0, z0)))


def _blueprint(p, budget, lv):
    W, c = p["W"], p["colours"]
    D = max(1.0, p["Dr"] * W)
    D = snap(min(D, 2.2), 0.01)
    hc, Hb = p["hc"], p["Hb"]
    al = np.radians(p["alpha"])
    diag = float(np.linalg.norm([W + 0.4, D + 0.6, Hb + 0.4]))
    f = feature_floor(diag)
    pw = snap(max(0.1, 0.04 * W, 3 * f), 0.01)
    bw = snap(max(0.16, 1.5 * pw), 0.01)
    yF, yB = -(D / 2 - pw / 2), D / 2 - pw / 2
    span = yB - yF
    Hf = snap(Hb - span * float(np.tan(al)), 0.01)
    if Hf < hc + 0.85:                                              # keep the front opening usable: lift the whole frame
        Hb = snap(Hb + hc + 0.85 - Hf, 0.01)
        Hf = snap(hc + 0.85, 0.01)
    al = float(np.arctan((Hb - Hf) / span))                          # the slope the snapped posts really give
    bp = Blueprint(KIND, budget, c)
    xp = W / 2 - pw / 2

    pd = loopcuts("z", lv["pc"]) + ([bevel("all", min(0.18 * pw, 0.02), lv["pb"])] if lv["pb"] else [])
    bp.add(PartSpec("posts_f", "post", None, "wood", {"type": "box", "size": [round(pw, 4), round(pw, 4), round(Hf, 4)]},
                    attach="ground", details=list(pd), pre=T(xp, yF, 0), mirror_ops=["x"], world=np.eye(4)))
    # side rails carry the back posts: a chain without a tilted part, so the codec keeps the posts exact
    bp.add(PartSpec("side_rails", "rail", "posts_f", "wood", {"type": "box", "size": [round(pw - 0.03, 4), round(span - 0.5 * pw, 4), 0.08]},
                    attach="between_posts", pre=T(xp, (yF + yB) / 2, 0.3), mirror_ops=["x"], world=np.eye(4)))
    # tilted beams on the post tops and the canopy on them
    tilt = R(float(np.degrees(al)), 0, 0)
    bp.add(PartSpec("beam_f", "beam", "posts_f", "wood", {"type": "box", "size": [round(W + 0.1, 4), round(bw, 4), round(bw, 4)]},
                    attach="post_tops", world=T(0, yF, Hf) @ tilt @ T(0, 0, -bw / 2)))
    Wc = W + 0.4
    Lc = snap(span / float(np.cos(al)) + 2 * p["ov"], 0.01)
    ns = lv["ns"]
    wst = snap(Wc / ns, 0.01)
    Wc = wst * ns
    mid = np.array([0.0, (yF + yB) / 2, (Hf + Hb) / 2])
    tc = 0.07
    sd = [bevel("all", min(0.2 * tc, 0.012), lv["sb"])] if lv["sb"] else []
    sa = T(*mid) @ tilt @ T(-Wc / 2 + wst / 2, 0, bw / 2)
    sb_ = T(*mid) @ tilt @ T(-Wc / 2 + 1.5 * wst, 0, bw / 2 + 0.006)
    bp.add(PartSpec("stripes_a", "canopy", "beam_f", "cloth_a", {"type": "box", "size": [round(wst, 4), round(Lc, 4), tc]},
                    attach="on_beams", details=list(sd), pre=sa, arrays=[{"mode": "linear", "count": ns // 2, "offset": [round(2 * wst, 4), 0.0, 0.0]}],
                    world=np.eye(4)))
    bp.add(PartSpec("stripes_b", "canopy", "stripes_a", "cloth_b", {"type": "box", "size": [round(wst + 0.012, 4), round(Lc - 0.03, 4), tc - 0.012]},
                    attach="on_beams", details=list(sd), pre=sb_, arrays=[{"mode": "linear", "count": ns // 2, "offset": [round(2 * wst, 4), 0.0, 0.0]}],
                    world=np.eye(4)))
    back = "back_wall" if p["wall"] else "posts_b"
    beam_b = PartSpec("beam_b", "beam", back, "wood", {"type": "box", "size": [round(W + 0.1, 4), round(bw, 4), round(bw, 4)]},
                    attach="post_tops", world=T(0, yB, Hb) @ tilt @ T(0, 0, -bw / 2))
    if p["wall"]:
        nw = 8 if W < 3 else 10
        wp = (W - 0.02 * (nw - 1)) / nw
        wd = [bevel("all", min(0.2 * wp, 0.02), 1)] if lv["pb"] else []
        _row(bp, "back_wall", "wall", "side_rails", "wood", {"type": "box", "size": [round(wp, 4), 0.1, round(Hb, 4)]},
             -W / 2 + wp / 2, yB, 0.0, nw, wp + 0.02, details=wd, attach="back")
    else:
        bp.add(PartSpec("posts_b", "post", "side_rails", "wood", {"type": "box", "size": [round(pw, 4), round(pw, 4), round(Hb, 4)]},
                        attach="ground", details=list(pd), pre=T(xp, yB, 0), mirror_ops=["x"], world=np.eye(4)))
    bp.add(beam_b)

    # front valance: boards hanging from the canopy's front edge
    nf = lv["nf"]
    wf = Wc / nf
    ef = mid + (R(float(np.degrees(al)), 0, 0)[:3, :3] @ np.array([0.0, -Lc / 2, bw / 2]))     # front edge, bottom face
    lf = 0.2
    _row(bp, "flaps", "valance", "stripes_a", "cloth_b", {"type": "box", "size": [round(0.7 * wf, 4), 0.03, lf]},
         -Wc / 2 + wf / 2, ef[1] + 0.035, ef[2] - lf + 0.045, nf, wf, attach="front_edge")

    # counter: body (6 cm above the ground, 4 cm behind the posts' front plane), top plank, planks on its front
    Wb = W - 2 * pw + 0.04
    Dc = 0.5 * D
    yb0 = -D / 2 + 0.04
    zb0 = 0.06
    bp.add(PartSpec("counter", "counter", "posts_f", "counter", {"type": "box", "size": [round(Wb, 4), round(Dc, 4), round(hc - 0.08 - zb0, 4)]},
                    attach="between_posts", details=loopcuts("x", lv["cc"] // 2), world=T(0, yb0 + Dc / 2, zb0)))
    Wt = W - 2 * pw + 0.08
    Dtp = Dc + 0.2
    ytp0 = yb0 - 0.14
    bp.add(PartSpec("counter_top", "counter_top", "counter", "counter", {"type": "box", "size": [round(Wt, 4), round(Dtp, 4), 0.08]},
                    attach="on_body", details=loopcuts("x", lv["cc"] // 2), world=T(0, ytp0 + Dtp / 2, hc - 0.08)))
    npl = lv["np"]
    wpl = (Wb - 0.06 - 0.02 * (npl - 1)) / npl
    _row(bp, "planks", "counter_plank", "counter", "wood", {"type": "box", "size": [round(wpl, 4), 0.05, round(hc - 0.08 - zb0 - 0.1, 4)]},
         -Wb / 2 + 0.03 + wpl / 2, yb0 - 0.005, zb0 + 0.05, npl, wpl + 0.02, attach="counter_front")

    # goods on the counter top (z = hc): crates | baskets with fruit | sacks
    zt = hc
    ygood = ytp0 + Dtp / 2 + 0.03
    Wi = W - 2 * pw - 0.12
    nc, nbk, nsk = p["crates"], p["baskets"], p["sacks"]
    cw, bd, sw = 0.34, 0.3, 0.28

    def need(cw_, bd_, sw_):
        return nc * (cw_ + 0.05) + nbk * (1.25 * bd_ + 0.05) + nsk * (sw_ + 0.05) + 0.16

    while need(cw, bd, sw) > Wi:                      # fit the three rows on the counter (never overlapping)
        if nsk > 0:
            nsk -= 1
        elif nc > 2:
            nc -= 1
        elif nbk > 2:
            nbk -= 1
        else:
            cw, bd, sw = 0.9 * cw, 0.9 * bd, 0.9 * sw
    cd, ch, bh = 0.32, 0.2, 0.18
    pc_, pb_, ps_ = cw + 0.05, 1.25 * bd + 0.05, sw + 0.05
    x_c = -Wi / 2 + cw / 2
    cdet = [bevel("all", min(0.12 * ch, 0.02), lv["cb"])] if lv["cb"] else []
    _row(bp, "crates", "crate", "counter_top", "wood", {"type": "box", "size": [round(cw, 4), cd, ch]}, x_c, ygood, zt, nc, pc_, details=cdet)
    if p["stack"] and nc >= 3:
        _row(bp, "crates_top", "crate", "crates", "wood", {"type": "box", "size": [round(cw, 4), cd, ch * 0.9]},
             x_c + 0.5 * pc_, ygood, zt + ch, nc - 1, pc_, details=cdet, attach="on_crates")
    x_b = x_c + (nc - 1) * pc_ + cw / 2 + 0.08 + 0.625 * bd
    bk = [("taper", {"axis": "z", "factor": 1.25})]
    _row(bp, "baskets", "basket", "counter_top", "goods_a", {"type": "cyl", "segments": lv["bs"], "size": [round(bd, 4), round(bd, 4), bh]},
         x_b, ygood, zt, nbk, pb_, details=bk)
    fs = 0.14
    fruit_arr = [{"mode": "linear", "count": 2, "offset": [0.0, round(0.17, 4), 0.0]}]
    _row(bp, "fruit", "fruit", "baskets", "goods_b", {"type": "uvsphere", "segments": max(6, lv["bs"] // 2), "rings": lv["fr"], "size": [fs, fs, fs]},
         x_b, ygood - 0.085, zt + bh - 0.7 * fs, nbk, pb_, extra_arrays=fruit_arr, attach="in_baskets")
    if nsk:
        x_s = x_b + (nbk - 1) * pb_ + 0.625 * bd + 0.1 + sw / 2
        _row(bp, "sacks", "sack", "counter_top", "goods_a", {"type": "box", "size": [round(sw, 4), 0.26, 0.34]},
             x_s, ygood, zt, nsk, ps_, details=[("taper", {"axis": "z", "factor": 0.6})])
    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    return finish(KIND, BUDGETS, _params, _blueprint, LEVELS, START, rng, budget, preset, cfg)
