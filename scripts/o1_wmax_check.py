"""D52 O1: validate the closed-form w_max (kernel.width_fit) on every width op of the NF corpus, and measure what the
decoder mask would do to the real tokens. Corpus as o1_clamp_census (pilot yielded + the 45 + the 7; never H1/H2).

Per width op (inset width, extrude inset > 0, bevel width), on the mesh the kernel has just before the op:
  - wmax_ms: closed-form time (selection + prep + thresholds), vs clamp_ms: the D22 bisection it replaces
    (13 real runs: what one clamp costs);
  - builds_at_wmax: the real op at w_max builds (must be 100 %);
  - tight: the real op at w*(1 + 1e-3) fails (else the closed form is conservative there: reported, with the gap
    found by a 40-step bisection);
  - real_le_wmax: the program's own (NF) width <= w_max (must be 100 %, else the mask would remove a real width);
  - codec: the real width's length bin; rule A (advisor: bin legal iff its largest decodable width, residual
    +-step/2, rounded to 4 dp, <= w_max) -> masked_real_A; rule B (bin legal iff its smallest decodable width
    <= w_max; the residual is then capped so the width <= w_max) -> masked_real_B.
Usage: PYTHONHASHSEED=0 python scripts/o1_wmax_check.py OUT [--jobs 8]
"""
import argparse
import gzip
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from o1_clamp_census import corpus  # noqa: E402
from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.gen import generate  # noqa: E402
from polyzero.ir.validator import analyse  # noqa: E402
from polyzero.kernel import ops, prims, selectors  # noqa: E402
from polyzero.kernel.build import apply as kernel_apply  # noqa: E402
from polyzero.kernel.mesh import KernelError  # noqa: E402
from polyzero.kernel.width_fit import op_wmax  # noqa: E402
from polyzero.kernel.width_nf import normalise, trace  # noqa: E402
from polyzero.model import width_mask as M  # noqa: E402
from polyzero.model.actions import DEFAULTS, Q, scale_of  # noqa: E402

_CFG = None


def runner(mesh, kind, selector, cfg):
    if kind == "bevel":
        chosen = selectors.edges(mesh, selector, cfg)
        prep = ops.bevel_prep(mesh, chosen)
        return lambda w, seg=1: ops.bevel(mesh, chosen, w, seg, cfg, prep)
    chosen = selectors.faces(mesh, selector, cfg)
    prep = ops.inset_prep(mesh, chosen)
    return lambda w, seg=None: ops.inset(mesh, chosen, w, prep)


def builds(run, w, seg):
    try:
        run(w, seg)
        return True
    except KernelError:
        return False


def bins_of(q):
    n, (r0, r1) = DEFAULTS["length_bins"], DEFAULTS["length_range"]
    lo, hi = math.log(r0 * q.d), math.log(r1 * q.d)
    return lo, (hi - lo) / (n - 1), n


def job(item):
    global _CFG
    if _CFG is None:
        _CFG = load_config()
    cfg = _CFG
    src, name, spec = item
    if src == "gen/not_yielded":
        return []
    prog = generate(*spec, cfg) if src.startswith("gen") else ir.load(ROOT / spec)
    _, prog = analyse(prog, cfg)
    clamped = {(e.part, e.index) for e in trace(prog, cfg).events if e.what == "clamp"}
    prog, _, counts = normalise(prog, cfg)
    assert not any(k.startswith(("b_", "c_", "d_")) for k in counts)  # no op dropped: indices still align
    q = Q(scale_of(prog, cfg))
    lo, step, n = bins_of(q)
    out = []
    for part in prog.parts:
        mesh = None
        for index, op in enumerate(part.ops):
            p = op.params
            width = p.get("width") if op.kind in ("inset", "bevel") else (p.get("inset") if op.kind == "extrude" else None)
            if width:
                sel = p["edges"] if op.kind == "bevel" else p["faces"]
                seg = p.get("segments", 1)
                t0 = time.perf_counter()
                wmax, info = op_wmax(mesh, op.kind, sel, cfg, M.top_width(q.d), M.edges(q.d))
                ms = 1000 * (time.perf_counter() - t0)
                rec = {"src": src, "name": name, "part": part.name, "index": index, "kind": op.kind,
                       "width": width, "wmax": wmax, "info": info, "wmax_ms": ms,
                       "was_clamped": (part.name, index) in clamped}
                if op.kind == "bevel":  # the vectorised planarity check = the scalar reference path, bit for bit
                    rec["scalar_equal"] = (wmax, info) == op_wmax(mesh, op.kind, sel, cfg, M.top_width(q.d),
                                                                  M.edges(q.d), vector=False)
                if wmax is not None:
                    run = runner(mesh, op.kind, sel, cfg)
                    t0 = time.perf_counter()
                    for _ in range(13):
                        builds(run, width, seg)
                    rec["clamp_ms"] = 1000 * (time.perf_counter() - t0)
                    rec["builds_at_wmax"] = builds(run, wmax, seg) if math.isfinite(wmax) else None
                    if math.isfinite(wmax):
                        rec["tight"] = not builds(run, wmax * (1 + 1e-3), seg)
                        if not rec["tight"]:
                            low, high = wmax, wmax * 4
                            if builds(run, high, seg):
                                rec["gap"] = ">4x"
                            else:
                                for _ in range(40):
                                    mid = (low + high) / 2
                                    if builds(run, mid, seg):
                                        low = mid
                                    else:
                                        high = mid
                                rec["gap"] = low / wmax
                    rec["real_le_wmax"] = width <= wmax
                    k, r = q.log(width, n, DEFAULTS["length_range"])
                    rec["bin"], rec["res"] = k, r
                    rec["masked_real_A"] = not M.legal_rule_a(q.d, wmax)[k]
                    rec["masked_real_B"] = not M.legal_bins(q.d, wmax)[k]
                    try:
                        M.check_real(q.d, wmax, width)
                        rec["check_real"] = True
                    except ValueError:
                        rec["check_real"] = False
                    rec["edge_bin"] = k in (0, n - 1)
                out.append(rec)
            mesh = prims.make(p) if op.kind == "prim" else kernel_apply(mesh, op, cfg)
            mesh = mesh.finalize(cfg["planar_tol_m"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    assert os.environ.get("PYTHONHASHSEED") == "0"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(a.jobs) as pool:
        recs = [r for rs in pool.map(job, list(corpus()), chunksize=8) for r in rs]
    with gzip.open(out / "wmax_rows.jsonl.gz", "wt") as f:
        for r in recs:
            f.write(json.dumps(r, sort_keys=True, default=str) + "\n")
    groups = defaultdict(list)
    for r in recs:
        g = r["src"] + ("/" + r["name"].split("/")[0] if r["src"].startswith("gen") else "")
        groups[(g, r["kind"])].append(r)
        groups[("ALL", r["kind"])].append(r)
    summary = {}
    for (g, kind), rs in sorted(groups.items()):
        fin = [r for r in rs if r["wmax"] is not None]
        s = {"ops": len(rs), "wmax_none": Counter(json.dumps(r["info"]) for r in rs if r["wmax"] is None),
             "infinite": sum(1 for r in fin if not math.isfinite(r["wmax"])),
             "not_builds_at_wmax": sum(1 for r in fin if r.get("builds_at_wmax") is False),
             "not_tight": sum(1 for r in fin if r.get("tight") is False),
             "gaps": sorted((r["gap"] for r in fin if "gap" in r), key=str)[:10],
             "real_gt_wmax": sum(1 for r in fin if not r["real_le_wmax"]),
             "masked_real_A": sum(1 for r in fin if r["masked_real_A"]),
             "masked_real_B": sum(1 for r in fin if r["masked_real_B"]),
             "check_real_fail": sum(1 for r in fin if not r["check_real"]),
             "masked_A_was_clamped": sum(1 for r in fin if r["masked_real_A"] and r["was_clamped"]),
             "was_clamped": sum(1 for r in fin if r["was_clamped"]),
             "edge_bin": sum(1 for r in fin if r["edge_bin"]),
             "planar_bisect": sum(1 for r in fin if r["info"].get("planar_bisect")),
             "scalar_not_equal": sum(1 for r in rs if r.get("scalar_equal") is False),
             "wmax_ms_mean": round(float(np.mean([r["wmax_ms"] for r in rs])), 3),
             "clamp_ms_mean": round(float(np.mean([r["clamp_ms"] for r in fin])), 3) if fin else None,
             "ratio_real_over_wmax_p50_p99_max": [round(float(x), 4) for x in np.quantile(
                 [r["width"] / r["wmax"] for r in fin if math.isfinite(r["wmax"]) and r["wmax"] > 0] or [0], [.5, .99, 1])]}
        s["wmax_none"] = dict(s["wmax_none"])
        summary[f"{g}:{kind}"] = s
        print(f"{g:32s} {kind:8s} " + " ".join(f"{k}={v}" for k, v in s.items()))
    (out / "wmax_summary.json").write_text(json.dumps({"ops": len(recs), "wall_s": round(time.time() - t0, 1),
                                                       "summary": summary}, indent=1, sort_keys=True, default=str))
    print("ops", len(recs), "wall", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
