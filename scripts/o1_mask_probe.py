"""D52 O1 exhaustive mask probe (advisor review change 3): 0 too-wide raises below w_max.

Contexts (mesh just before a width op, op kind, selector):
  - corpus: every width op of the NF corpus (pilot yielded + the 45 + the 7; never H1/H2);
  - harness: every OP-with-a-width child of the D50 sibling harness (well + watchtower, both rules: uniform and the
    frozen empirical histogram), on the open part's mesh before that op (whatever width the child asked for).
Per context: w_max = width_fit.op_wmax; probe widths = every length-bin bottom / centre / top (residual -step/2, 0,
+step/2) for D of that program, rounded to the IR's 4 decimals as decode does, kept if in (0, w_max]; plus
floor4(w_max) (the rule-B cap) and 32 uniform points in (0, w_max]. Every probe runs the real op (bevel with 1 and 2
segments). Reported: contexts, probes, failures by code (too-wide must be 0; any other code is listed separately:
e.g. a width-independent error at small widths).
Usage: PYTHONHASHSEED=0 python scripts/o1_mask_probe.py OUT [--jobs 8]
"""
import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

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
from polyzero.kernel.width_nf import normalise  # noqa: E402
from polyzero.model.actions import DEFAULTS, Q, encode, scale_of  # noqa: E402

WIDTH = ("inset", "extrude", "bevel")
_CFG = None


def width_of(op):
    p = op.params
    return p.get("width") if op.kind in ("inset", "bevel") else (p.get("inset") if op.kind == "extrude" else None)


def contexts(prog, cfg, only_last=None):
    """(mesh before op, op) for each width op (only_last: only the last non-xform op of part `only_last`)."""
    for part in prog.parts:
        if only_last is not None and part.name != only_last:
            continue
        mesh = None
        seq = part.ops
        last = None
        if only_last is not None:
            last = max(i for i, op in enumerate(seq) if op.kind != "xform")
        for index, op in enumerate(seq):
            if op.kind in WIDTH and (last is None or index == last):
                yield mesh, op
            if last is not None and index == last:
                return
            mesh = prims.make(op.params) if op.kind == "prim" else kernel_apply(mesh, op, cfg)
            mesh = mesh.finalize(cfg["planar_tol_m"])


def probe_widths(wmax, d):
    n, (r0, r1) = DEFAULTS["length_bins"], DEFAULTS["length_range"]
    lo, hi = math.log(r0 * d), math.log(r1 * d)
    step = (hi - lo) / (n - 1)
    ws = set()
    for k in range(n):
        for off in (-step / 2, 0.0, step / 2):
            w = round(math.exp(lo + k * step + off), 4)
            if 0 < w <= wmax:
                ws.add(w)
    cap = math.floor(wmax * 1e4) / 1e4
    if cap > 0:
        ws.add(cap)
    ws.update(wmax * k / 32 for k in range(1, 33))
    return sorted(ws)


def run_op(mesh, kind, selector, w, seg, cfg):
    if kind == "bevel":
        chosen = selectors.edges(mesh, selector, cfg)
        ops.bevel(mesh, chosen, w, seg, cfg)
    else:
        ops.inset(mesh, selectors.faces(mesh, selector, cfg), w)


def probe(mesh, op, d, cfg, tag):
    sel = op.params["edges"] if op.kind == "bevel" else op.params["faces"]
    if mesh is None:
        return {"tag": tag, "skip": "no_mesh"}
    wmax, info = op_wmax(mesh, op.kind, sel, cfg)
    rec = {"tag": tag, "kind": op.kind, "info": info, "probes": 0, "fail": Counter()}
    if wmax is None or not math.isfinite(wmax):
        rec["wmax"] = None if wmax is None else "inf"
        return rec
    rec["wmax"] = wmax
    for w in probe_widths(wmax, d):
        for seg in ((1, 2) if op.kind == "bevel" else (1,)):
            rec["probes"] += 1
            try:
                run_op(mesh, op.kind, sel, w, seg, cfg)
            except KernelError as e:
                rec["fail"][e.code] += 1
    rec["fail"] = dict(rec["fail"])
    return rec


def corpus_job(item):
    global _CFG
    _CFG = _CFG or load_config()
    cfg = _CFG
    src, name, spec = item
    if src == "gen/not_yielded":
        return []
    prog = generate(*spec, cfg) if src.startswith("gen") else ir.load(ROOT / spec)
    prog, _, _ = normalise(prog, cfg)
    _, prog = analyse(prog, cfg)
    d = scale_of(prog, cfg)
    return [probe(m, op, d, cfg, src.split("/")[0]) for m, op in contexts(prog, cfg)]


def harness_items():
    import leaf_sibling_build as L
    cfg = load_config()
    streams = {m: encode(ir.load(ROOT / "examples" / f"{m}.yaml"), cfg) for m in ("well", "watchtower")}
    shapes = defaultdict(list)
    for toks in streams.values():
        for x in toks:
            if x["t"] not in ("BEGIN", "END"):
                shapes[x["t"]].append(x)
    emp = L.Empirical(json.loads((ROOT / "docs/m2/stop_c/token_field_hist.json").read_bytes()), shapes)
    out = []
    for rule, e in (("uniform", None), ("empirical", emp)):
        for m, toks in streams.items():
            q = Q(toks[0]["D"])
            for t in range(1, len(toks)):
                for k in L.alternatives(toks, t, shapes, random.Random(t), e):
                    if k["t"] == "OP" and k.get("kind") in WIDTH:
                        out.append((f"harness/{rule}", L.complete(toks[:t] + [k], q)))
    return out


def harness_job(item):
    global _CFG
    _CFG = _CFG or load_config()
    cfg = _CFG
    tag, toks = item
    import leaf_sibling_build as L
    prog = L.program_of(toks, cfg)
    if prog is None or isinstance(prog, Exception):
        return [{"tag": tag, "skip": "decode"}]
    errors, prog = analyse(prog, cfg)
    if errors:
        return [{"tag": tag, "skip": "invalid"}]
    open_part = prog.parts[-1].name if prog.parts else None
    try:
        return [probe(m, op, toks[0]["D"], cfg, tag) for m, op in contexts(prog, cfg, only_last=open_part)]
    except KernelError as e:  # the parent prefix itself does not build: nothing to probe
        return [{"tag": tag, "skip": f"prefix_{e.code}"}]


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
        recs = [r for rs in pool.map(corpus_job, list(corpus()), chunksize=8) for r in rs]
        recs += [r for rs in pool.map(harness_job, harness_items(), chunksize=4) for r in rs]
    summary = defaultdict(lambda: {"contexts": 0, "skipped": Counter(), "wmax_none": Counter(), "probes": 0,
                                   "fail": Counter()})
    for r in recs:
        s = summary[r["tag"]]
        if "skip" in r:
            s["skipped"][r["skip"]] += 1
            continue
        s["contexts"] += 1
        if r["wmax"] is None or r["wmax"] == "inf":
            s["wmax_none"][json.dumps(r["info"]) if r["wmax"] is None else "inf"] += 1
            continue
        s["probes"] += r["probes"]
        s["fail"].update(r["fail"])
    summary = {k: {kk: dict(vv) if isinstance(vv, Counter) else vv for kk, vv in v.items()} for k, v in summary.items()}
    too_wide = sum(v["fail"].get(c, 0) for v in summary.values() for c in ("inset_too_wide", "bevel_too_wide"))
    result = {"wall_s": round(time.time() - t0, 1), "too_wide_raises": too_wide, "summary": summary}
    (out / "mask_probe.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(result, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
