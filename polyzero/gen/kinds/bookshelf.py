"""bookshelf (medieval_fantasy): open-front wooden bookcase 0.8-2.5 m tall with 2-6 shelves, rows of
books of varied heights (some leaning 15-40 deg, some lying flat), optional scrolls and candle on top;
solid plinth or corner feet, slatted/open/solid back.

Tree: base_plinth [-> feet] -> sides -> {top_cornice -> {scrolls -> scroll_tie, candle_dish -> candle -> flame},
      back_panel, shelves -> {book_rows, lean_books, flat_books -> flat_book_top}}.
Flush rule: cornice overhangs sides; shelves are inset inside sides and stop short of front/back edges;
books in linear arrays are spaced >= 4 mm apart; leaning books rest on shelf tops and lean against rows;
stacked flat books have shrinking footprints and rotated yaws.
"""
import numpy as np

from ..grammar import Blueprint, PartSpec, R, T, chance, draw, draw_int, feature_floor, fit_budget, snap
from ..parts_medieval_b import cuts, distinct, fit, linear_array_part, palette, unique_colour

KIND = "bookshelf"
FAMILY = "medieval_fantasy"
BUDGETS = ("small", "medium")
TAGS = ("array", "tilted", "open_frame", "hierarchy")

BASE = {
    "wood": "#7A5234",
    "wood2": "#5C3D26",
    "book_a": "#9E3530",
    "book_b": "#2F5B8C",
    "book_c": "#3A6B46",
    "book_d": "#8C6D32",
    "parchment": "#E8DCC2",
    "candle": "#F4ECD8",
    "flame": "#FFB830",
    "metal": "#6E737D",
}
WOODS = ("#7A5234", "#5C3D26", "#8F6340", "#4A2E1F", "#6B4C35")
BOOKS = ("#9E3530", "#2F5B8C", "#3A6B46", "#8C6D32", "#6B3A75", "#B5632E", "#4A4E59")

# bevel: 0/1/2 on cornice/plinth; book_bevel: 0/1 on books; cuts: loopcuts on case/books; seg: scrolls/candle
LEVELS = [
    {"bevel": 0, "book_bevel": 0, "cuts": 0, "bcuts": 0, "seg": 6},
    {"bevel": 1, "book_bevel": 0, "cuts": 0, "bcuts": 1, "seg": 8},
    {"bevel": 1, "book_bevel": 1, "cuts": 0, "bcuts": 0, "seg": 8},
    {"bevel": 1, "book_bevel": 1, "cuts": 1, "bcuts": 1, "seg": 10},
    {"bevel": 2, "book_bevel": 1, "cuts": 1, "bcuts": 1, "seg": 12},
    {"bevel": 2, "book_bevel": 1, "cuts": 2, "bcuts": 2, "seg": 14},
    {"bevel": 2, "book_bevel": 1, "cuts": 3, "bcuts": 3, "seg": 16},
    {"bevel": 2, "book_bevel": 1, "cuts": 4, "bcuts": 4, "seg": 16},
    {"bevel": 2, "book_bevel": 1, "cuts": 5, "bcuts": 5, "seg": 16},
    {"bevel": 2, "book_bevel": 1, "cuts": 6, "bcuts": 6, "seg": 16},
]
START = {"small": 1, "medium": 5}


def _params(rng, budget, preset):
    p = {}
    p["H"] = snap(draw(rng, preset, 1.70, 0.85, 2.50), 0.05)
    p["W"] = snap(draw(rng, preset, 0.95, 0.62, 1.40), 0.02)
    p["D"] = snap(draw(rng, preset, 0.34, 0.26, 0.44), 0.01)
    lo_sh = 2
    hi_sh = 3 if budget == "small" else 4
    p["n_shelves"] = draw_int(rng, preset, 3 if budget == "small" else 4, lo_sh, hi_sh)
    p["feet"] = False if preset == "plain" else chance(rng, 0.65 if preset == "varied" else 0.85)
    if preset == "plain":
        p["back_style"] = "slatted"
    elif preset == "hard":
        p["back_style"] = str(rng.choice(["open", "slatted", "solid"], p=[0.40, 0.50, 0.10]))
    else:
        p["back_style"] = str(rng.choice(["open", "slatted", "solid"], p=[0.25, 0.45, 0.30]))
    p["top_scrolls"] = True if preset == "plain" else chance(rng, 0.70)
    p["top_candle"] = False if preset == "plain" else chance(rng, 0.65 if preset == "hard" else 0.50)

    # Per-shelf layout: seed-deterministic book rows, leaning books, flat stacks
    shelves = []
    for k in range(p["n_shelves"]):
        if preset == "plain":
            sh = {
                "fill": draw(rng, preset, 0.65, 0.18, 0.90),
                "h1": draw(rng, preset, 0.78, 0.62, 0.88),
                "h2": draw(rng, preset, 0.66, 0.50, 0.80),
                "lean": k == 0,
                "lean_ang": draw(rng, preset, 24.0, 15.0, 38.0),
                "flat": k == 1,
                "flat_two": False,
                "split": False,
                "col1": "book_a" if k % 2 == 0 else "book_b",
                "col2": "book_b",
                "col_lean": "book_b",
                "col_flat": "book_a",
            }
        else:
            sh = {
                "fill": draw(rng, preset, 0.65, 0.18, 0.90),
                "h1": draw(rng, preset, 0.78, 0.62, 0.88),
                "h2": draw(rng, preset, 0.66, 0.50, 0.80),
                "lean": chance(rng, 0.50 if preset == "hard" else 0.45),
                "lean_ang": draw(rng, preset, 24.0, 15.0, 38.0),
                "flat": chance(rng, 0.40),
                "flat_two": chance(rng, 0.40),
                "split": chance(rng, 0.45),
                "col1": str(rng.choice(["book_a", "book_b", "book_c", "book_d"])),
                "col2": str(rng.choice(["book_a", "book_b", "book_c", "book_d"])),
                "col_lean": str(rng.choice(["book_a", "book_b", "book_c", "book_d"])),
                "col_flat": str(rng.choice(["book_a", "book_b", "book_c", "book_d"])),
            }
        shelves.append(sh)
    if not any(s["lean"] for s in shelves):
        shelves[0]["lean"] = True
    p["shelves"] = shelves

    c = palette(rng, BASE, preset, 0.08)
    if preset != "plain":
        c["wood"] = palette(rng, {"w": str(rng.choice(WOODS))}, preset, 0.06)["w"]
        c["wood2"] = c["wood"] if chance(rng, 0.55) else palette(rng, {"w": str(rng.choice(WOODS))}, preset, 0.06)["w"]
        chosen_books = list(rng.choice(BOOKS, size=4, replace=False))
        for key, bhex in zip(("book_a", "book_b", "book_c", "book_d"), chosen_books):
            c[key] = palette(rng, {key: str(bhex)}, preset, 0.06)[key]
    else:
        c["wood2"] = c["wood"]

    # Keep total distinct palette colours <= 6 across all parts that will be emitted
    if p["top_candle"]:
        # wood, book_a, book_b, candle, flame = 5; 6th is parchment (if scrolls) or wood2/metal
        if p["top_scrolls"]:
            c["wood2"] = c["wood"]
            c["metal"] = c["wood"]
        else:
            c["metal"] = c["wood2"] if c["wood2"] != c["wood"] else c["metal"]
        for s in shelves:
            for k in ("col1", "col2", "col_lean", "col_flat"):
                if s[k] in ("book_c", "book_d"):
                    s[k] = "book_a" if s[k] == "book_c" else "book_b"
    else:
        # wood, book_a, book_b, wood2 (4), parchment if scrolls (5), book_c (6)
        for s in shelves:
            for k in ("col1", "col2", "col_lean", "col_flat"):
                if s[k] == "book_d":
                    s[k] = "book_a"
                elif p["top_scrolls"] and c["wood2"] != c["wood"] and s[k] == "book_c":
                    s[k] = "book_b"

    if c["book_a"] == c["wood"]:
        c["book_a"] = BASE["book_a"]
    if c["book_b"] in (c["wood"], c["book_a"]):
        unique_colour(c, "book_b", ["wood", "wood2", "book_a"], BASE["book_b"])
    if c["parchment"] in (c["wood"], c["book_a"]):
        c["parchment"] = BASE["parchment"]
    # Guarantee >= 2 distinct book colours are actually placed on shelves (>= 3 palette colours even without top props)
    if len(shelves) >= 2 and shelves[0]["col1"] == shelves[1]["col1"]:
        shelves[1]["col1"] = "book_b" if shelves[0]["col1"] != "book_b" else "book_a"
    p["colours"] = c
    return p


def _blueprint(p, budget, lv):
    H, W, D = p["H"], p["W"], p["D"]
    diag = float(np.linalg.norm([W, D, H]))
    f = feature_floor(diag)
    bp = Blueprint(KIND, budget, p["colours"])

    t_side = snap(max(0.030, 0.032 * W, 2.5 * f), 0.002)
    t_shelf = snap(max(0.024, 0.85 * t_side, 2.5 * f), 0.002)
    t_top = snap(max(0.036, 1.15 * t_side, 2.5 * f), 0.002)
    h_leg = snap(max(0.08, 0.06 * H), 0.005) if p["feet"] else 0.0
    h_base = snap(max(0.055, 0.04 * H), 0.005)

    W_case = snap(W - 0.04, 0.005)
    D_case = snap(D - 0.03, 0.005)
    t_back = snap(max(0.016, 2.2 * f), 0.002)
    W_in = round(W_case - 2.0 * t_side, 4)
    D_in = round(D_case - (t_back + 0.015 if p["back_style"] != "open" else 0.02), 4)
    y_back_face = 0.5 * D_case - (t_back if p["back_style"] != "open" else 0.01)

    # Base plinth (+ optional side runner feet) -------------------------------------------------------------------
    if p["feet"]:
        df = snap(max(0.055, 1.6 * t_side, 3.0 * f), 0.005)
        bp.add(PartSpec("feet", "foot", None, "wood2",
                        {"type": "box", "size": [df, round(D - 0.02, 4), h_leg]},
                        attach="ground",
                        pre=T(0.5 * W - 0.65 * df, 0.0, 0.0),
                        mirror_ops=["x"], world=np.eye(4)))
        b_parent = "feet"
        b_attach = "on_feet"
    else:
        b_parent = None
        b_attach = "ground"

    bdet = cuts("x", min(lv["cuts"], 3), 0.2, 0.8) if lv["cuts"] >= 4 else []
    bw = fit(max(f, 0.15 * h_base), h_base, f)
    if lv["bevel"] and bw:
        bdet.append(("bevel", {"edges": "top_ring", "width": bw, "segments": lv["bevel"]}))
    bp.add(PartSpec("base_plinth", "base", b_parent, "wood",
                    {"type": "box", "size": [W, D, h_base]},
                    attach=b_attach, details=bdet, world=T(0, 0, h_leg)))

    # Side walls (mirrored in X) -----------------------------------------------------------------------------------
    z_case0 = h_leg + h_base
    z_case1 = snap(H - t_top, 0.005)
    H_case = round(z_case1 - z_case0, 4)
    sdet = cuts("z", min(lv["cuts"], 3), 0.2, 0.8)
    sw = fit(max(f, 0.14 * t_side), t_side, f)
    if lv["bevel"] and sw:
        sdet.append(("bevel", {"edges": "all", "width": sw, "segments": 1}))
    bp.add(PartSpec("sides", "side", "base_plinth", "wood",
                    {"type": "box", "size": [t_side, D_case, H_case]},
                    attach="on_plinth", details=sdet,
                    pre=T(0.5 * W_case - 0.5 * t_side, 0.0, z_case0),
                    mirror_ops=["x"], world=np.eye(4)))

    # Top cornice (overhangs sides cleanly) ------------------------------------------------------------------------
    W_top = round(W + 0.04, 4)
    D_top = round(D + 0.03, 4)
    tdet = cuts("x", min(lv["cuts"], 3), 0.2, 0.8) if lv["cuts"] >= 4 else []
    tw = fit(max(lv["bevel"] * f, 0.22 * t_top), t_top, f)
    if lv["bevel"] and tw:
        tdet.append(("bevel", {"edges": "top_ring", "width": tw, "segments": lv["bevel"]}))
    bp.add(PartSpec("top_cornice", "cornice", "sides", "wood",
                    {"type": "box", "size": [W_top, D_top, t_top]},
                    attach="on_sides_top", details=tdet, world=T(0, 0, z_case1)))
    z_top_surf = z_case1 + t_top

    # Shelves (linear array along Z, sunk 5 mm into sides, inset 12 mm from front of sides) -------------------------
    n_sh = p["n_shelves"]
    shelf_pitch = H_case / n_sh
    W_sh = round(W_in + 0.012, 4)
    D_sh = round(D_in - 0.006, 4)
    y_sh = round(0.5 * D_case - (t_back if p["back_style"] != "open" else 0.01) - 0.5 * D_sh - 0.004, 4)
    sh_det = cuts("x", max(0, lv["cuts"] - 1), 0.25, 0.75)
    shw = fit(max(f, 0.15 * t_shelf), t_shelf, f)
    if lv["bevel"] and shw:
        sh_det.append(("bevel", {"edges": "all", "width": shw, "segments": 1}))
    if n_sh > 1:
        bp.add(linear_array_part(
            "shelves", "shelf", "sides", "wood2",
            {"type": "box", "size": [W_sh, D_sh, t_shelf]},
            attach="between_sides",
            pre=T(0.0, y_sh, z_case0 + shelf_pitch),
            count=n_sh - 1, offset=[0.0, 0.0, shelf_pitch],
            details=sh_det,
        ))
        shelf_parent = "shelves"
    else:
        shelf_parent = "sides"

    # Back panel / slatted back rails ------------------------------------------------------------------------------
    if p["back_style"] == "solid":
        bp.add(PartSpec("back_panel", "back", "sides", "wood2",
                        {"type": "box", "size": [round(W_in + 0.006, 4), t_back, round(H_case - 0.010, 4)]},
                        attach="in_case_back",
                        world=T(0, round(0.5 * D_case - 0.5 * t_back - 0.006, 4), round(z_case0 + 0.005, 4))))
    elif p["back_style"] == "slatted":
        # One thin back rail per shelf along the rear upper edge of each compartment (leaves clear open window!)
        h_rail = snap(max(0.18 * shelf_pitch, 0.035, 2.5 * f), 0.002)
        bp.add(linear_array_part(
            "back_rails", "back", "sides", "wood2",
            {"type": "box", "size": [round(W_in + 0.006, 4), t_back, h_rail]},
            attach="back_of_shelves",
            pre=T(0.0, round(0.5 * D_case - 0.5 * t_back - 0.008, 4), round(z_case0 + shelf_pitch - h_rail + 0.004, 4)),
            count=n_sh, offset=[0.0, 0.0, shelf_pitch],
        ))

    # Books on each shelf ------------------------------------------------------------------------------------------
    max_parts = 24 if budget == "small" else 48
    clear_h = shelf_pitch - t_shelf - 0.018
    book_d = snap(min(0.66 * D_sh, 0.22), 0.005, low=0.10)
    if budget == "small":
        book_t = snap(max(0.068, 0.088 * W_in, 3.0 * f), 0.002)
        gap_b = snap(max(0.020, 0.30 * book_t, 1.5 * f), 0.001)
    else:
        book_t = snap(max(0.052, 0.066 * W_in, 3.0 * f), 0.002)
        gap_b = snap(max(0.018, 0.32 * book_t, 1.5 * f), 0.001)
    y_book = round(y_sh + 0.010, 4)

    for k in range(n_sh):
        if len(bp.parts) >= max_parts - 2:
            break
        sh = p["shelves"][k]
        z_floor = z_case0 if k == 0 else (z_case0 + k * shelf_pitch + t_shelf)
        par_k = "base_plinth" if k == 0 else shelf_parent
        h1 = snap(min(sh["h1"] * clear_h, clear_h - 0.01, 0.36), 0.005, low=0.08)
        h2 = snap(min(sh["h2"] * clear_h, clear_h - 0.01, 0.32), 0.005, low=0.07)
        x_left = -0.5 * W_in + 0.015
        x_right = 0.5 * W_in - 0.015
        usable_w = x_right - x_left

        # Book detail ops (upright books vs flat books: never loopcut across a thin thickness)
        bw_b = fit(max(f, 0.14 * book_t), book_t, f)
        safe_c1 = max(0, int(h1 / (2.5 * max(bw_b or f, f))) - 1)
        bcuts1 = min(lv["bcuts"], safe_c1)
        bdet1 = cuts("z", bcuts1, 0.15, 0.85) if bcuts1 > 0 else []
        if lv["book_bevel"] and bw_b:
            bdet1.append(("bevel", {"edges": "all", "width": bw_b, "segments": 1}))

        # Upright row 1 (from left): count follows free width * fill
        pitch = book_t + gap_b
        max_fit = max(1, int(np.floor((usable_w + gap_b) / pitch)))
        want_n = max(1, int(np.round((sh["fill"] * usable_w) / pitch)))
        max_n = min(want_n, max_fit)
        if sh["split"] and max_n >= 3 and len(bp.parts) + 2 < max_parts:
            n1 = max(1, max_n // 2)
            n2 = max_n - n1
        else:
            n1, n2 = max_n, 0

        bp.add(linear_array_part(
            f"books_{k}_a", "book", par_k, sh["col1"],
            {"type": "box", "size": [book_t, book_d, h1]},
            attach="on_shelf",
            pre=T(round(x_left + 0.5 * book_t, 4), y_book, round(z_floor, 4)),
            count=n1, offset=[pitch, 0.0, 0.0], details=bdet1,
        ))
        x_row_end = x_left + (n1 - 1) * pitch + book_t

        if n2 > 0 and len(bp.parts) + 1 < max_parts:
            bt2 = snap(max(0.88 * book_t, 3.0 * f), 0.002)
            bd2 = snap(min(0.88 * book_d, book_d - 0.012), 0.005, low=0.08)
            pitch2 = bt2 + gap_b
            x2_start = x_row_end + gap_b + 0.5 * bt2
            bw_b2 = fit(max(f, 0.14 * bt2), bt2, f)
            safe_c2 = max(0, int(h2 / (2.5 * max(bw_b2 or f, f))) - 1)
            bcuts2 = min(lv["bcuts"], safe_c2)
            bdet2 = cuts("z", bcuts2, 0.15, 0.85) if bcuts2 > 0 else []
            if lv["book_bevel"] and bw_b2:
                bdet2.append(("bevel", {"edges": "all", "width": bw_b2, "segments": 1}))
            bp.add(linear_array_part(
                f"books_{k}_b", "book", par_k, sh["col2"],
                {"type": "box", "size": [bt2, bd2, h2]},
                attach="on_shelf",
                pre=T(round(x2_start, 4), y_book, round(z_floor, 4)),
                count=n2, offset=[pitch2, 0.0, 0.0], details=bdet2,
            ))
            x_row_end = x2_start + (n2 - 1) * pitch2 + 0.5 * bt2

        # Leaning book resting against the end of the upright row (tilted 15-38 deg)
        if sh["lean"] and len(bp.parts) + 1 < max_parts:
            ang = sh["lean_ang"]
            sa, ca = float(np.sin(np.radians(ang))), float(np.cos(np.radians(ang)))
            hl = snap(min(0.85 * h1, clear_h * 0.85), 0.005, low=0.07)
            tl = snap(max(0.92 * book_t, 2.5 * f), 0.002)
            dl = snap(min(0.76 * book_d, book_d - 0.024), 0.005, low=0.07)
            # Tilted by R(0, -ang, 0): top-left corner at x_origin - 0.5*tl*ca - hl*sa touches x_row_end - 0.002
            need_span = hl * sa + tl * ca
            if x_row_end + need_span < x_right - 0.02:
                lbw = fit(max(f, 0.14 * tl), tl, f)
                ldet = [("bevel", {"edges": "all", "width": lbw, "segments": 1})] if (lv["book_bevel"] and lbw) else []
                bevel_lift = lbw * (ca + sa) if ldet else 0.0
                x_org = x_row_end - 0.003 + 0.5 * tl * ca + hl * sa
                z_org = z_floor + 0.5 * tl * sa - bevel_lift - 0.003
                bp.add(PartSpec(
                    f"lean_{k}", "book", par_k, sh["col_lean"],
                    {"type": "box", "size": [tl, dl, hl]},
                    attach="leaning_on_row", details=ldet,
                    world=T(round(x_org, 4), round(y_book + 0.002, 4), round(z_org, 4)) @ R(0, -ang, 0),
                ))
                x_row_end = x_org + 0.5 * tl * ca + 0.012

        # Flat-lying book (or 2 stacked flat books) in remaining right space
        if sh["flat"] and len(bp.parts) + 1 < max_parts:
            space_r = x_right - x_row_end - 0.015
            fw = snap(min(space_r, max(0.14, 0.65 * h1)), 0.005)
            fd = snap(min(0.85 * book_d, 0.16), 0.005)
            ft = snap(max(0.024, 0.9 * book_t, 2.5 * f), 0.002)
            if fw >= 0.09 and fd >= 0.08 and ft * 2.2 < clear_h:
                xf = x_right - 0.5 * fw - 0.005
                fdet = []
                fbw = fit(max(f, 0.14 * ft), ft, f)
                if lv["book_bevel"] and fbw:
                    fdet.append(("bevel", {"edges": "all", "width": fbw, "segments": 1}))
                bp.add(PartSpec(
                    f"flat_{k}", "book", par_k, sh["col_flat"],
                    {"type": "box", "size": [fw, fd, ft]},
                    attach="flat_on_shelf", details=fdet,
                    world=T(round(xf, 4), round(y_book, 4), round(z_floor, 4)),
                ))
                if sh["flat_two"] and len(bp.parts) + 1 < max_parts:
                    fw2 = snap(0.82 * fw, 0.005, low=0.06)
                    fd2 = snap(0.82 * fd, 0.005, low=0.06)
                    ft2 = snap(max(0.85 * ft, 2.2 * f), 0.002)
                    fdet2 = []
                    fbw2 = fit(max(f, 0.14 * ft2), ft2, f)
                    if lv["book_bevel"] and fbw2:
                        fdet2.append(("bevel", {"edges": "all", "width": fbw2, "segments": 1}))
                    bp.add(PartSpec(
                        f"flat_{k}_top", "book", f"flat_{k}", sh["col1"],
                        {"type": "box", "size": [fw2, fd2, ft2]},
                        attach="stacked_on_book", details=fdet2,
                        world=T(round(xf, 4), round(y_book, 4), round(z_floor + ft, 4)) @ R(0, 0, 7.5),
                    ))

    # Optional scrolls and candle on top_cornice -------------------------------------------------------------------
    if p["top_scrolls"] and len(bp.parts) + 2 <= max_parts:
        ds = snap(max(0.042, 0.14 * D, 3.0 * f), 0.002)
        ls = snap(min(0.32 * W, 0.85 * D), 0.01, low=0.14)
        xs_pos = -0.24 * W if p["top_candle"] else -0.10 * W
        bp.add(linear_array_part(
            "top_scrolls", "scroll", "top_cornice", "parchment",
            {"type": "cyl", "segments": lv["seg"], "size": [ds, ds, ls]},
            attach="on_cornice_top",
            pre=T(round(xs_pos, 4), round(-0.5 * ls, 4), round(z_top_surf + 0.5 * ds * float(np.cos(np.pi / lv["seg"])), 4)) @ R(-90, 0, 0),
            count=2, offset=[round(1.18 * ds, 4), 0.0, 0.0],
        ))
        # Ribbon tie on first scroll
        bp.add(PartSpec(
            "scroll_tie", "tie", "top_scrolls", "book_a",
            {"type": "cyl", "segments": lv["seg"], "size": [round(1.18 * ds, 4), round(1.18 * ds, 4), round(0.14 * ls, 4)]},
            attach="around_scroll",
            world=T(round(xs_pos, 4), round(-0.07 * ls, 4), round(z_top_surf + 0.5 * ds * float(np.cos(np.pi / lv["seg"])), 4)) @ R(-90, 0, 0),
        ))

    if p["top_candle"] and len(bp.parts) + 3 <= max_parts:
        xc = 0.25 * W if p["top_scrolls"] else 0.18 * W
        d_dish = snap(max(0.10, 0.30 * D, 4.0 * f), 0.005)
        h_dish = snap(max(0.018, 2.2 * f), 0.002)
        bp.add(PartSpec("candle_dish", "holder", "top_cornice", "metal",
                        {"type": "cyl", "segments": lv["seg"], "size": [d_dish, d_dish, h_dish]},
                        attach="on_cornice_top",
                        details=[("taper", {"axis": "z", "factor": 1.25})],
                        world=T(round(xc, 4), 0.0, round(z_top_surf, 4))))
        d_can = snap(max(0.45 * d_dish, 2.5 * f), 0.002)
        h_can = snap(max(0.09, 0.07 * H), 0.005)
        bp.add(PartSpec("top_candle", "candle", "candle_dish", "candle",
                        {"type": "cyl", "segments": lv["seg"], "size": [d_can, d_can, h_can]},
                        attach="on_dish",
                        world=T(round(xc, 4), 0.0, round(z_top_surf + h_dish, 4))))
        d_fl = snap(max(0.55 * d_can, 2.2 * f), 0.002)
        h_fl = snap(max(1.8 * d_fl, 2.5 * f), 0.002)
        bp.add(PartSpec("candle_flame", "flame", "top_candle", "flame",
                        {"type": "cone", "segments": max(6, lv["seg"] // 2), "size": [d_fl, d_fl, h_fl]},
                        attach="wick",
                        world=T(round(xc, 4), 0.0, round(z_top_surf + h_dish + h_can - 0.15 * h_fl, 4))))

    return bp


def sample(rng, budget, preset, cfg=None):
    return blueprint(rng, budget, preset, cfg)[0]


def blueprint(rng, budget, preset, cfg=None):
    if budget not in BUDGETS:
        raise ValueError(f"{KIND}: budget {budget} not in {BUDGETS}")
    p = _params(rng, budget, preset)
    prog, _, bp, _ = fit_budget(lambda lv: _blueprint(p, budget, lv), budget, LEVELS, START[budget], cfg)
    return prog, bp
