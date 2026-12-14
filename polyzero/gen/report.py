"""M2 step 4 pilot report: python -m polyzero.gen.report --out out/gen_pilot [--seeds 200] [--workers 4]

Per kind x budget x preset over seeds 0..N-1:
  yield     = the generator builds a program AND it passes every full Judge gate (judge.checks.check, hidden too);
  codec     = on yielded programs: encode -> decode(residuals=True) -> build; silhouette IoU over the orbit views
              in the ORIGINAL's rig at judge.res (judge.soft.mean_iou, the D24 gate metric); bar IoU >= 0.995
              and full gates pass on the decoded program, on 100 %; also the count at IoU exactly 1.000;
  features  = bench.target_features.features on yielded programs; hard-preset shares vs the bars, each tag
              pooled only over kinds whose TAGS allow it (small_colour: every kind);
  coverage  = linear / radial array, mirror op, part mirror, PRE xform, each detail op, parent depth >= 2,
              every budget: count of yielded programs per kind (gap = 0 everywhere);
  checks    = the grammar's contact and flush (no coincident / flush-coplanar cross-part faces) asserts,
              re-run on every yielded program, plus the Judge's floating_part gate;
  contact sheets (16 random yielded samples per kind), YAML bytes per program, generation programs/s on
  `workers` processes (one thread each).
Writes report.md, report.json, rows.jsonl, sheet_<kind>.png and samples/*.yaml under --out.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

HARD_BARS = {"tilted": 0.24, "open_frame": 0.29, "small_colour": 0.29, "thin": 0.27, "axisym": 0.13}
KIND_TAG = {"tilted": "tilted", "open_frame": "open_frame", "thin": "thin", "axisym": "axisym",
            "small_colour": None}
COVERAGE = ("linear_array", "radial_array", "mirror_op", "part_mirror", "pre_xform", "taper", "loopcut",
            "extrude", "inset", "bevel", "depth_2")
ACTIONS = Path(__file__).resolve().parents[1] / "model" / "actions.py"


def _init():
    import torch
    torch.set_num_threads(1)


def _yaml_bytes(program):
    from ..ir.files import _yaml
    from ..ir.schema import to_dict
    return len(_yaml().safe_dump(to_dict(program), sort_keys=False, default_flow_style=None).encode("utf-8"))


def _np(x):
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def coverage_flags(program):
    by_name = {p.name: p for p in program.parts}

    def depth(p):
        d = 0
        while p.parent is not None:
            d, p = d + 1, by_name[p.parent]
        return d

    ops = [(p, i, op) for p in program.parts for i, op in enumerate(p.ops)]
    flags = {
        "linear_array": any(op.kind == "array" and op.params["mode"] == "linear" for _, _, op in ops),
        "radial_array": any(op.kind == "array" and op.params["mode"] == "radial" for _, _, op in ops),
        "mirror_op": any(op.kind == "mirror" for _, _, op in ops),
        "part_mirror": any(p.mirror != "none" for p in program.parts),
        "pre_xform": any(len(p.ops) > 2 and p.ops[1].kind == "xform"
                         and any(o.kind in ("array", "mirror") for o in p.ops[2:]) for p in program.parts),
        "depth_2": any(depth(p) >= 2 for p in program.parts),
    }
    for kind in ("taper", "loopcut", "extrude", "inset", "bevel"):
        flags[kind] = any(op.kind == kind for _, _, op in ops)
    return flags


def silhouettes(parts, views, cfg):
    from ..render import rasterise, triangle_soup
    return _np(rasterise(triangle_soup(parts), views, cfg["judge"]["res"], cfg)[1]) >= 0


def evaluate(job):
    """One (kind, budget, preset, seed) -> row dict."""
    from ..bench.target_features import features
    from ..judge.checks import check
    from ..judge.soft import mean_iou
    from ..kernel import build
    from ..model.actions import decode, encode
    from ..render import camera_rig, frame, triangle_soup
    from . import generate
    from .grammar import GenError, config, contact_assert, flush_faces, tris_of

    kind, budget, preset, seed = job
    cfg = config()
    row = {"kind": kind, "budget": budget, "preset": preset, "seed": seed}
    t0 = time.perf_counter()
    try:
        prog = generate(kind, budget, preset, seed, cfg)
    except Exception as e:  # noqa: BLE001 - every generator failure is a yield miss, recorded by type
        row.update(built=False, error=f"{type(e).__name__}: {e}"[:160], gen_s=time.perf_counter() - t0)
        return row
    row["gen_s"] = time.perf_counter() - t0
    parts = build(prog, cfg)
    fails = check(parts, prog, cfg)
    lo, hi = cfg["budget_tiers"][budget]["tris"]
    tris = tris_of(parts)
    row.update(built=True, failures=sorted(dict.fromkeys(f.code for f in fails)), yielded=not fails, tris=tris,
               tris_in_range=lo <= tris <= hi, parts=len(prog.parts), built_parts=len(parts),
               bytes=_yaml_bytes(prog), coverage=coverage_flags(prog))
    try:
        contact_assert(parts, cfg)
        row["contact_ok"] = True
    except GenError:
        row["contact_ok"] = False
    row["flush_pairs"] = len(flush_faces(parts, cfg))
    if fails:
        return row
    ft = features(prog, cfg, parts)
    fc = cfg["features"]
    row["features"] = {"tilted": bool(ft["tilted"]), "open_frame": ft["hole_views"] >= fc["open_frame_views"],
                       "small_colour": bool(ft["small_colours"]), "thin": bool(ft["thin"]),
                       "axisym": ft["selfsim"] >= fc["axisym_min"], "selfsim": ft["selfsim"]}
    try:
        tokens = encode(prog, cfg)
        dec = decode(tokens, cfg, residuals=True)
        dparts = build(dec, cfg)
        dfails = check(dparts, dec, cfg)
        orbit = cfg["render"]["orbit_views"]
        views = camera_rig(cfg, *frame(triangle_soup(parts)["verts"].reshape(-1, 3)))[:orbit]
        iou = mean_iou(silhouettes(parts, views, cfg), silhouettes(dparts, views, cfg), orbit)
        row["codec"] = {"ok": True, "tokens": len(tokens), "iou": iou, "gates": not dfails,
                        "failures": sorted(dict.fromkeys(f.code for f in dfails))}
    except Exception as e:  # noqa: BLE001
        row["codec"] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:160], "iou": 0.0, "gates": False}
    return row


def gate_row(job):
    """(kind, budget, preset, seed) -> (job, error or None, sorted failure codes): the yield test's unit."""
    from ..judge.checks import check
    from ..kernel import build
    from . import generate
    from .grammar import config
    cfg = config()
    try:
        prog = generate(*job, cfg)
    except Exception as e:  # noqa: BLE001
        return job, f"{type(e).__name__}: {e}"[:160], []
    return job, None, sorted(dict.fromkeys(f.code for f in check(build(prog, cfg), prog, cfg)))


def gen_only(job):
    from . import generate
    t0 = time.perf_counter()
    try:
        generate(*job)
    except Exception:  # noqa: BLE001
        pass
    return time.perf_counter() - t0


def _cells(kinds_filter=None):
    from . import PRESETS, registry
    out = []
    for kind, mod in registry().items():
        if kinds_filter and kind not in kinds_filter:
            continue
        for budget in mod.BUDGETS:
            for preset in PRESETS:
                out.append((kind, budget, preset))
    return out


def summarise(rows, cfg):
    from . import registry
    kinds = registry()
    cells = {}
    for r in rows:
        cells.setdefault((r["kind"], r["budget"], r["preset"]), []).append(r)
    table = []
    for (kind, budget, preset), rs in cells.items():
        built = [r for r in rs if r["built"]]
        good = [r for r in built if r["yielded"]]
        codec = [r["codec"] for r in good]
        ious = [c["iou"] for c in codec]
        tris = [r["tris"] for r in built]
        fail = Counter(c for r in built for c in r["failures"])
        fail.update(r["error"].split(":")[0] + ": " + r["error"].split(":", 1)[1][:60].strip()
                    for r in rs if not r["built"])
        table.append({
            "kind": kind, "budget": budget, "preset": preset, "n": len(rs), "built": len(built),
            "yielded": len(good), "yield": len(good) / max(len(rs), 1),
            "failures": dict(fail.most_common(6)),
            "tris_min": min(tris, default=0), "tris_median": float(np.median(tris)) if tris else 0,
            "tris_max": max(tris, default=0),
            "tris_in_range": sum(r["tris_in_range"] for r in built) / max(len(built), 1),
            "codec_n": len(codec),
            "codec_pass": sum(c["ok"] and c["iou"] >= 0.995 and c["gates"] for c in codec),
            "codec_exact": sum(c["ok"] and c["iou"] == 1.0 for c in codec),
            "codec_iou_min": min(ious, default=None),
            "codec_failures": dict(Counter(f for c in codec for f in c.get("failures", [])
                                           + ([c["error"][:60]] if not c["ok"] else [])).most_common(4)),
        })
    tiers, presets = ("tiny", "small", "medium"), ("plain", "varied", "hard")
    table.sort(key=lambda t: (list(kinds).index(t["kind"]), tiers.index(t["budget"]), presets.index(t["preset"])))

    hard = {}
    for tag, bar in HARD_BARS.items():
        pool = [k for k, m in kinds.items() if KIND_TAG[tag] is None or KIND_TAG[tag] in m.TAGS]
        rs = [r for r in rows if r["preset"] == "hard" and r["kind"] in pool and r.get("features")]
        hit = sum(r["features"][tag] for r in rs)
        per_kind = {k: round(sum(r["features"][tag] for r in rs if r["kind"] == k)
                             / max(sum(r["kind"] == k for r in rs), 1), 3) for k in pool}
        hard[tag] = {"pool": pool, "n": len(rs), "hits": hit, "share": hit / max(len(rs), 1), "bar": bar,
                     "ok": hit / max(len(rs), 1) >= bar, "per_kind": per_kind}

    good = [r for r in rows if r.get("yielded")]
    cover = {}
    for kind in kinds:
        mine = [r for r in good if r["kind"] == kind]
        cover[kind] = {f: sum(r["coverage"][f] for r in mine) for f in COVERAGE}
        for b in ("tiny", "small", "medium"):
            cover[kind][f"budget_{b}"] = sum(r["budget"] == b for r in mine)
    total = {f: sum(cover[k][f] for k in kinds) for f in next(iter(cover.values()))}
    gaps = [f for f, v in total.items() if v == 0]

    built = [r for r in rows if r["built"]]
    gen_err = Counter(r["error"].split(":")[0] for r in rows if not r["built"])
    grammar_err = Counter(("contact" if "contact:" in r["error"] else "flush" if "flush faces" in r["error"]
                           else "other") for r in rows if not r["built"])
    checks = {
        "programs_built": len(built),
        "contact_assert_ok": sum(r["contact_ok"] for r in built),
        "flush_assert_ok": sum(r["flush_pairs"] == 0 for r in built),
        "floating_part_gate_failures": sum("floating_part" in r["failures"] for r in built),
        "generation_errors_by_type": dict(gen_err),
        "generation_errors_from_asserts": dict(grammar_err),
    }
    bytes_ = {k: {"mean": round(float(np.mean([r["bytes"] for r in good if r["kind"] == k])), 1),
                  "median": float(np.median([r["bytes"] for r in good if r["kind"] == k])),
                  "max": int(max(r["bytes"] for r in good if r["kind"] == k))}
              for k in kinds if any(r["kind"] == k for r in good)}
    bytes_["all"] = {"mean": round(float(np.mean([r["bytes"] for r in good])), 1) if good else 0,
                     "median": float(np.median([r["bytes"] for r in good])) if good else 0}
    return {"cells": table, "hard": hard, "coverage": cover, "coverage_total": total, "coverage_gaps": gaps,
            "checks": checks, "bytes": bytes_}


def contact_sheets(rows, out, cfg, per_kind=16, px=160):
    from ..bench.contact_sheet import shade, write_png
    from ..ir.files import save
    from ..kernel import build
    from ..render import camera_rig, frame, triangle_soup
    from . import generate, registry
    (out / "samples").mkdir(parents=True, exist_ok=True)
    written = {}
    for kind in registry():
        pool = [r for r in rows if r["kind"] == kind and r.get("yielded")]
        if not pool:
            continue
        rng = np.random.default_rng(0)
        pick = [pool[i] for i in sorted(rng.choice(len(pool), size=min(per_kind, len(pool)), replace=False))]
        tiles = []
        for r in pick:
            prog = generate(kind, r["budget"], r["preset"], r["seed"], cfg)
            save(prog, out / "samples" / f"{kind}_{r['budget']}_{r['preset']}_{r['seed']}.yaml")
            soup = triangle_soup(build(prog, cfg))
            views = [v for v in camera_rig(cfg, *frame(soup["verts"].reshape(-1, 3)))
                     if v["name"] in ("game", "orbit_0")]
            views.sort(key=lambda v: v["name"] != "game")
            img = shade(soup, prog.palette, views, px, cfg)
            tile = np.concatenate(list(img), axis=1)
            tile[:, -2:] = 200
            tile[-2:, :] = 200
            tiles.append(tile)
        while len(tiles) % 4:
            tiles.append(np.full_like(tiles[0], 255))
        grid = np.concatenate([np.concatenate(tiles[i:i + 4], axis=1) for i in range(0, len(tiles), 4)], axis=0)
        path = out / f"sheet_{kind}.png"
        write_png(path, grid)
        written[kind] = {"png": path.name, "samples": [f"{r['budget']}/{r['preset']}/{r['seed']}" for r in pick]}
    return written


def _fmt_pct(x):
    return f"{100 * x:.1f}%"


def markdown(meta, s, sheets):
    L = ["# M2 step 4: procedural generator pilot", "",
         f"seeds 0..{meta['seeds'] - 1} per cell; workers {meta['workers']} (1 thread each); "
         f"PYTHONHASHSEED={meta['pythonhashseed']}; wall {meta['wall_s']:.0f} s", "",
         f"`polyzero/model/actions.py` sha256 `{meta['actions_sha256']}`", "",
         "## Yield and codec", "",
         "yield = builds and passes every full Judge gate. codec = yielded programs whose round trip has IoU >= 0.995 "
         "and passes the full gates (bar: 100%); exact = IoU 1.000.", "",
         "| kind | budget | preset | yield | tris min/med/max | in tier | codec pass | exact | IoU min | top failures |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for c in s["cells"]:
        fails = ", ".join(f"{k} x{v}" for k, v in c["failures"].items()) or "-"
        iou = f"{c['codec_iou_min']:.4f}" if c["codec_iou_min"] is not None else "-"
        L.append(f"| {c['kind']} | {c['budget']} | {c['preset']} | {c['yielded']}/{c['n']} ({_fmt_pct(c['yield'])}) "
                 f"| {c['tris_min']}/{c['tris_median']:.0f}/{c['tris_max']} | {_fmt_pct(c['tris_in_range'])} "
                 f"| {c['codec_pass']}/{c['codec_n']} | {c['codec_exact']} | {iou} | {fails} |")
    L += ["", f"Every cell >= 90%: **{meta['verdict']['yield']}**. Codec 100%: **{meta['verdict']['codec']}**.", "",
          "## Hard preset feature shares", "",
          "| tag | pool | n | share | bar | ok | per kind |", "|---|---|---|---|---|---|---|"]
    for tag, h in s["hard"].items():
        L.append(f"| {tag} | {', '.join(h['pool'])} | {h['n']} | {_fmt_pct(h['share'])} | {_fmt_pct(h['bar'])} "
                 f"| {'yes' if h['ok'] else 'NO'} | {', '.join(f'{k} {v:.2f}' for k, v in h['per_kind'].items())} |")
    keys = list(s["coverage_total"])
    L += ["", "## Coverage (yielded programs with the feature)", "",
          "| kind | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for kind, row in s["coverage"].items():
        L.append(f"| {kind} | " + " | ".join(str(row[k]) for k in keys) + " |")
    L.append("| **all** | " + " | ".join(str(s["coverage_total"][k]) for k in keys) + " |")
    L += ["", f"Gaps: **{', '.join(s['coverage_gaps']) or 'none'}**.", "",
          "## Checks", "",
          "Grammar asserts at emit time: contact (every non-root part, mirror copies included, touches its parent "
          "within the weld distance) and flush (no two parts have faces in one plane facing the same way with "
          "shared area: stacked contact has opposite normals, sinks are buried). Re-run on every built program:", ""]
    c = s["checks"]
    L += [f"- programs built: {c['programs_built']}; contact assert ok: {c['contact_assert_ok']}; "
          f"flush assert ok: {c['flush_assert_ok']}; Judge floating_part failures: {c['floating_part_gate_failures']}",
          f"- generation errors by type: {c['generation_errors_by_type'] or 'none'}; "
          f"from the asserts: {c['generation_errors_from_asserts'] or 'none'}", "",
          "## Size and speed", ""]
    for k, b in s["bytes"].items():
        L.append(f"- YAML bytes per program, {k}: mean {b['mean']}, median {b['median']}"
                 + (f", max {b['max']}" if "max" in b else ""))
    L += [f"- generation: {meta['throughput']['programs_per_s']:.1f} programs/s on {meta['workers']} processes "
          f"({meta['throughput']['n']} programs, {meta['throughput']['wall_s']:.1f} s; "
          f"mean {1000 * meta['throughput']['mean_s']:.0f} ms per program per process)", "",
          "## Contact sheets", ""]
    for kind, w in sheets.items():
        L.append(f"- `{w['png']}`: game view + front, 16 random yielded samples (budget/preset/seed: "
                 f"{', '.join(w['samples'])}); YAML in `samples/`")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="out/gen_pilot")
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--kinds", default="")
    ap.add_argument("--throughput-seeds", type=int, default=20)
    a = ap.parse_args(argv)
    if a.workers > 4:
        raise SystemExit("at most 4 workers")
    from .grammar import config
    cfg = config()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cells = _cells([k for k in a.kinds.split(",") if k])
    jobs = [(k, b, p, s) for (k, b, p) in cells for s in range(a.seeds)]
    ctx = mp.get_context("spawn")
    t0 = time.time()
    rows = []
    with ctx.Pool(a.workers, initializer=_init) as pool:
        for i, row in enumerate(pool.imap_unordered(evaluate, jobs, chunksize=4)):
            rows.append(row)
            if (i + 1) % 250 == 0:
                print(f"{i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
        wall = time.time() - t0
        tjobs = [(k, b, p, s) for (k, b, p) in cells for s in range(a.throughput_seeds)]
        t1 = time.time()
        times = pool.map(gen_only, tjobs, chunksize=4)
        twall = time.time() - t1
    rows.sort(key=lambda r: (r["kind"], r["budget"], r["preset"], r["seed"]))
    with open(out / "rows.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    s = summarise(rows, cfg)
    sheets = contact_sheets(rows, out, cfg)
    meta = {"seeds": a.seeds, "workers": a.workers, "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
            "wall_s": wall, "actions_sha256": hashlib.sha256(ACTIONS.read_bytes()).hexdigest(),
            "throughput": {"n": len(tjobs), "wall_s": twall, "programs_per_s": len(tjobs) / max(twall, 1e-9),
                           "mean_s": float(np.mean(times))}}
    meta["actions_sha256_expected_prefix_ok"] = meta["actions_sha256"].startswith("75e2d3c4")
    meta["verdict"] = {
        "yield": "PASS" if all(c["yield"] >= 0.90 for c in s["cells"]) else "FAIL",
        "codec": "PASS" if all(c["codec_pass"] == c["codec_n"] for c in s["cells"]) else "FAIL",
        "hard": "PASS" if all(h["ok"] for h in s["hard"].values()) else "FAIL",
        "coverage": "PASS" if not s["coverage_gaps"] else "FAIL",
        "flush": "PASS" if s["checks"]["flush_assert_ok"] == s["checks"]["programs_built"] else "FAIL",
    }
    (out / "report.json").write_text(json.dumps({"meta": meta, **s, "sheets": sheets}, indent=1, default=float))
    (out / "report.md").write_text(markdown(meta, s, sheets))
    print(json.dumps(meta["verdict"]), f"wall {wall:.0f}s")
    return meta["verdict"]


if __name__ == "__main__":
    main()
