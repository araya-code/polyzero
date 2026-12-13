"""D40(2): structure features of a target set, so a new held-out set can match the 45's shares
(not stacked for or against a builder fix). Report only; reads true programs, never used by the builder.

  python -m polyzero.bench.target_features [--folder targets/m1v2] [--tiers 1 2]

Per prop (numbers in config `features:`):
  tilted       parts with a local axis at 10-80 degrees elevation in the world (all xforms composed;
               round prims with size x == y use their local z only)
  hole_views   orbit views at judge.res whose silhouette encloses >= hole_min_px background pixels;
               a prop with >= open_frame_views such views is an open frame; hole_px = enclosed pixels summed
  small_colours  used palette colours on < small_colour_share of the orbit pixels (+ the smallest share)
  thin         built parts whose smallest extent along their own principal axes < thin_rel x the bounding-
               sphere diameter
  prims / box_cyl  prim count and how many are box or cyl; parts, tris, budget
  selfsim      orbit self-similarity: mean silhouette IoU of orbit views 1.. against view 0 at judge.res;
               a prop with selfsim >= axisym_min is near-axisymmetric (advisor, H1 freeze review: these
               reached T 5/5 in M1.7, so the share must match the 45's)
quota_table() compares a set to a reference set (the 45) per tier with the rules in features.quotas.
"""
import argparse
from pathlib import Path

import numpy as np
import yaml

from .. import ir
from ..config import load_config
from ..kernel import build
from ..kernel.ops import rotation
from ..render import triangle_soup
from ..render.raster import rasterise
from ..render.rig import camera_rig, frame
from .refine_examples import ROOT

ROUND = ("cyl", "cone", "uvsphere", "icosphere", "torus")


def _frame_rotation(part):
    """The rotation part of the frame a part gives its children: the composed xform rotates (kernel/build.py:
    rigid = R_xform @ rigid; arrays and scale are not inherited)."""
    r = np.eye(3)
    for op in part.ops:
        if op.kind == "xform":
            r = rotation(op.params.get("rotate", [0, 0, 0])) @ r
    return r


def _copy_rotations(part):
    """The part's own orientation per copy, in its parent's frame: xform rotates compose, and a radial array
    multiplies the copies (copy i = R_after @ R_array(i) @ R_before), as kernel/ops.array places them."""
    rs = [np.eye(3)]
    for op in part.ops:
        if op.kind == "xform":
            rs = [rotation(op.params.get("rotate", [0, 0, 0])) @ r for r in rs]
        elif op.kind == "array" and op.params.get("mode") == "radial":
            p = op.params
            step = p["angle"] / p["count"] if p["angle"] == 360 else p["angle"] / (p["count"] - 1)
            k = "xyz".index(p["axis"])
            out = []
            for i in range(p["count"]):
                deg = [0.0, 0.0, 0.0]
                deg[k] = i * step
                out += [rotation(deg) @ r for r in rs]
            rs = out
    return rs


def _elevations(part, by_name=None):
    """Elevation (degrees) of each local axis that defines the part's orientation, in the WORLD frame: the parent
    chain's frames composed (D40(2)(ii) "all xforms composed"; H2 freeze review R1), every radial-array copy."""
    world = np.eye(3)
    p = part
    while by_name and p.parent:
        p = by_name[p.parent]
        world = _frame_rotation(p) @ world
    prim = next((op.params for op in part.ops if op.kind == "prim"), None)
    axes = [2] if prim and prim["type"] in ROUND and abs(prim["size"][0] - prim["size"][1]) < 1e-9 else [0, 1, 2]
    return [float(np.degrees(np.arcsin(min(1.0, abs(r[2, k]))))) for r in (world @ c for c in _copy_rotations(part))
            for k in axes]


def tilted(program, cfg=None):
    """Names of parts with a local axis between tilt_deg[0] and tilt_deg[1] elevation (world frame, parents and
    radial-array copies included)."""
    lo, hi = (cfg or load_config())["features"]["tilt_deg"]
    by_name = {p.name: p for p in program.parts}
    return [p.name for p in program.parts if any(lo <= e <= hi for e in _elevations(p, by_name))]


def holes(mask, min_px):
    """Enclosed background pixels of a (res, res) silhouette: background not 4-connected to the border."""
    bg = ~mask
    reach = np.zeros_like(bg)
    reach[0, :], reach[-1, :], reach[:, 0], reach[:, -1] = bg[0, :], bg[-1, :], bg[:, 0], bg[:, -1]
    while True:
        grown = reach.copy()
        grown[1:, :] |= reach[:-1, :]
        grown[:-1, :] |= reach[1:, :]
        grown[:, 1:] |= reach[:, :-1]
        grown[:, :-1] |= reach[:, 1:]
        grown &= bg
        if (grown == reach).all():
            break
        reach = grown
    enclosed = int((bg & ~reach).sum())
    return enclosed if enclosed >= min_px else 0


def _thin(parts, diameter, rel):
    out = []
    for p in parts:
        v = p.mesh.verts - p.mesh.verts.mean(axis=0)
        if len(v) < 3:
            continue
        _, _, axes = np.linalg.svd(v, full_matrices=False)
        proj = v @ axes.T
        if float((proj.max(axis=0) - proj.min(axis=0)).min()) < rel * diameter:
            out.append(p.name)
    return out


def features(program, cfg, parts=None):
    f = cfg["features"]
    parts = parts if parts is not None else build(program, cfg)
    soup = triangle_soup(parts)
    centre, radius = frame(soup["verts"].reshape(-1, 3))
    views = camera_rig(cfg, centre, radius)
    orbit = cfg["render"]["orbit_views"]
    _, ids = rasterise(soup, views[:orbit], cfg["judge"]["res"], cfg)
    ids = ids.cpu().numpy()
    hit = ids >= 0
    per_view = [holes(hit[v], f["hole_min_px"]) for v in range(orbit)]
    sims = [(hit[v] & hit[0]).sum() / max((hit[v] | hit[0]).sum(), 1) for v in range(1, orbit)]
    colours = soup["colour"][ids[hit]]
    share = np.bincount(colours, minlength=len(program.palette)) / max(len(colours), 1)
    used = sorted({p.color for p in parts})
    small = [int(c) for c in used if share[c] < f["small_colour_share"]]
    prims = [op.params["type"] for p in program.parts for op in p.ops if op.kind == "prim"]
    return {"tilted": tilted(program, cfg), "hole_views": int(sum(h > 0 for h in per_view)),
            "hole_px": int(sum(per_view)), "small_colours": small,
            "small_share_min": round(float(min(share[c] for c in small)), 4) if small else None,
            "thin": _thin(parts, 2 * radius, f["thin_rel"]),
            "prims": len(prims), "box_cyl": sum(t in ("box", "cyl") for t in prims),
            "parts": len(program.parts), "tris": len(soup["verts"]), "budget": program.budget,
            "selfsim": round(float(np.mean(sims)), 4)}


def summary(rows, cfg):
    f = cfg["features"]
    n = len(rows)
    frames = [r["hole_px"] for r in rows if r["hole_views"] >= f["open_frame_views"]]
    prims = sum(r["prims"] for r in rows)
    return {"n": n,
            "tilted": sum(bool(r["tilted"]) for r in rows),
            "open_frame": len(frames),
            "open_frame_hole_px_median": float(np.median(frames)) if frames else None,
            "small_colour": sum(bool(r["small_colours"]) for r in rows),
            "small_share_min": min((r["small_share_min"] for r in rows if r["small_share_min"] is not None), default=None),
            "thin": sum(bool(r["thin"]) for r in rows),
            "axisym": sum(r["selfsim"] >= f["axisym_min"] for r in rows),
            "box_cyl_pct": round(100.0 * sum(r["box_cyl"] for r in rows) / max(prims, 1), 1),
            "parts_mean": round(float(np.mean([r["parts"] for r in rows])), 2) if rows else 0,
            "tris_mean": round(float(np.mean([r["tris"] for r in rows])), 1) if rows else 0,
            "small_budgets": sum(r["budget"] != "tiny" for r in rows),
            "box_baseline_max": max((r["box_baseline"] for r in rows if "box_baseline" in r), default=None),
            "box_baseline_mean": (round(float(np.mean([r["box_baseline"] for r in rows])), 4)
                                  if rows and all("box_baseline" in r for r in rows) else None)}


def quota_table(rows, ref, cfg, key="quotas"):
    """D40(2) quotas (advisor, 11 Dec): per tier, the set vs the reference (the 45) by the same code.
    key "quotas_h2" (M2 plan, advisor 13 Dec): a larger, mixed-budget set. Structure counts are compared as the
    45's count scaled to the set's tier size (tolerance scaled too), parts/tris means over tiny props only, and
    props per tier and budgets per set must equal the configured counts."""
    q = cfg["features"][key]
    scaled = bool(q.get("scale"))
    out = []

    def add(name, tier, value, refv, rule, ok):
        out.append({"quota": name, "tier": tier, "value": value, "ref": refv, "rule": rule, "ok": bool(ok)})

    for t in sorted({r["tier"] for r in ref}):
        s = summary([r for r in rows if r["tier"] == t], cfg)
        g = summary([r for r in ref if r["tier"] == t], cfg)
        f = s["n"] / g["n"] if scaled and g["n"] else 1.0
        want_n = q["props"][str(t)] if scaled else g["n"]
        add("props", t, s["n"], want_n, "equal", s["n"] == want_n)
        for name in ("tilted", "open_frame", "small_colour", "thin", "axisym"):
            tol = (q[name][str(t)] if isinstance(q[name], dict) else q[name]) * f
            refv = round(g[name] * f, 2)
            add(name, t, s[name], refv, f"45{'(scaled)' if scaled else ''} +- {tol:g}", abs(s[name] - refv) <= tol + 1e-9)
        if scaled:  # parts/tris means compare like with like: tiny props only
            s = {**s, **{k: v for k, v in summary([r for r in rows if r["tier"] == t and r["budget"] == "tiny"], cfg).items()
                         if k in ("parts_mean", "tris_mean")}}
        if g["open_frame"]:
            lo, hi = q["open_frame_hole_px_ratio"]
            v, m = s["open_frame_hole_px_median"], g["open_frame_hole_px_median"]
            add("open_frame_hole_px_median", t, v, m, f"x{lo}-x{hi} of 45", v is not None and lo * m <= v <= hi * m)
        add("small_share_min", t, s["small_share_min"], g["small_share_min"], f">= {q['small_share_floor']}",
            s["small_share_min"] is None or s["small_share_min"] >= q["small_share_floor"])
        add("box_cyl_pct", t, s["box_cyl_pct"], g["box_cyl_pct"], f"45 +- {q['box_cyl_points']} pts",
            abs(s["box_cyl_pct"] - g["box_cyl_pct"]) <= q["box_cyl_points"])
        add("parts_mean", t, s["parts_mean"], g["parts_mean"], f"{q['parts_mean']}",
            q["parts_mean"][0] <= s["parts_mean"] <= q["parts_mean"][1])
        add("tris_mean", t, s["tris_mean"], g["tris_mean"], f"{q['tris_mean']}",
            q["tris_mean"][0] <= s["tris_mean"] <= q["tris_mean"][1])
        if s["box_baseline_mean"] is not None and g["box_baseline_mean"] is not None:
            add("box_baseline_max", t, s["box_baseline_max"], g["box_baseline_max"], f"<= {q['box_baseline_max']}",
                s["box_baseline_max"] <= q["box_baseline_max"])
            add("box_baseline_mean", t, s["box_baseline_mean"], g["box_baseline_mean"],
                f"45 +- {q['box_baseline_mean_tol']}",
                abs(s["box_baseline_mean"] - g["box_baseline_mean"]) <= q["box_baseline_mean_tol"])
    if scaled:
        for b, want in q["budgets"].items():
            n = sum(r["budget"] == b for r in rows)
            add(f"budget_{b}", "all", n, want, "equal", n == want)
        return out
    small = sum(r["budget"] != "tiny" for r in rows)
    add("small_budgets", "all", small, sum(r["budget"] != "tiny" for r in ref), f"<= {q['small_budgets_max']}",
        small <= q["small_budgets_max"])
    return out


def load_set(folder, tiers=None):
    folder = Path(folder)
    tier = yaml.safe_load((folder / "difficulty.yaml").read_text(encoding="utf-8"))
    from .m1_targets import SET_META
    names = sorted(p.stem for p in folder.glob("[0-9a-z]*.yaml") if p.stem not in SET_META)
    return [(n, tier[n], ir.load(folder / f"{n}.yaml")) for n in names if not tiers or tier[n] in tiers]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="targets/m1v2")
    ap.add_argument("--tiers", nargs="+", type=int)
    args = ap.parse_args(argv)
    cfg = load_config()
    rows = []
    for name, tier, prog in load_set(ROOT / args.folder, args.tiers):
        r = dict(name=name, tier=tier, **features(prog, cfg))
        rows.append(r)
        print(f"{name:26s} t{tier} tilted {len(r['tilted'])} holes {r['hole_views']}v/{r['hole_px']}px "
              f"small {r['small_colours']} thin {len(r['thin'])} box_cyl {r['box_cyl']}/{r['prims']} "
              f"parts {r['parts']:2d} tris {r['tris']:4d} {r['budget']} selfsim {r['selfsim']:.3f}", flush=True)
    for t in sorted({r["tier"] for r in rows}):
        print(f"tier {t}:", summary([r for r in rows if r["tier"] == t], cfg))
    print("all:", summary(rows, cfg))
    return rows


if __name__ == "__main__":
    main()
