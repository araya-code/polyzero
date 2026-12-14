"""D52 O1 step 1 (advisor review change 2): D22 clamps and no-ops per kind, measured before the normal form lands.

Corpus: every row of the 5,400-program generator pilot (regenerated from kind/budget/preset/seed; yielded and not
yielded reported apart), the 45 (targets/m1v2) and the 7 (examples). Never H1/H2.
For every program: kernel.width_nf.trace (one uncached build with the observe-only hook) -> events per op; then the NF
check on every program that builds: NF builds byte-identical (verts, faces, frames), NF makes no repair, NF is
idempotent (normalise(NF) == NF). Writes OUT/census.json (+ rows.jsonl.gz) and prints a summary.
Usage: PYTHONHASHSEED=0 python scripts/o1_clamp_census.py OUT [--jobs 8]
"""
import argparse
import gzip
import json
import os
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.gen import generate  # noqa: E402
from polyzero.ir.schema import to_dict  # noqa: E402
from polyzero.kernel.build import build  # noqa: E402
from polyzero.kernel.width_nf import normalise, trace  # noqa: E402

WIDTH_KINDS = ("inset", "extrude", "bevel")
_CFG = None


def outcome(prog, cfg):
    return tuple((p.name, p.mesh.verts.tobytes(), tuple(p.mesh.faces), p.frame.tobytes()) for p in build(prog, cfg))


def job(item):
    global _CFG
    if _CFG is None:
        _CFG = load_config()
    cfg = _CFG
    src, name, spec = item
    row = {"src": src, "name": name}
    try:
        prog = generate(*spec, cfg) if src.startswith("gen") else ir.load(ROOT / spec)
    except Exception as e:  # noqa: BLE001
        row["gen_error"] = f"{type(e).__name__}: {e}"
        return row
    ops = Counter(op.kind for p in prog.parts for op in p.ops)
    row["ops"] = {k: ops[k] for k in WIDTH_KINDS}
    t0 = time.perf_counter()
    t = trace(prog, cfg)
    row["trace_ms"] = 1000 * (time.perf_counter() - t0)
    if t.error:
        row["build_error"] = t.error
        return row
    row["events"] = [[e.kind, e.what, e.asked, e.use] for e in t.events]
    if t.events:
        try:
            nf, _, counts = normalise(prog, cfg)
        except Exception as e:  # noqa: BLE001 - NFError: excluded and counted
            row["nf_error"] = getattr(e, "code", type(e).__name__)
            return row
        row["nf_counts"] = counts
        a, b = outcome(prog, cfg), outcome(nf, cfg)
        row["nf_identical"] = a == b
        row["nf_same_faces"] = [(x[0], x[2]) for x in a] == [(y[0], y[2]) for y in b]
        if row["nf_same_faces"]:
            row["nf_max_dv"] = max(float(np.abs(np.frombuffer(x[1]) - np.frombuffer(y[1])).max(initial=0.0))
                                   for x, y in zip(a, b))
        row["nf_rounded"] = sum(1 for e in t.events if e.what == "clamp")
        row["nf_clean"] = not trace(nf, cfg).events
        from polyzero.gen.report import silhouettes
        from polyzero.judge.checks import check
        from polyzero.judge.soft import mean_iou
        from polyzero.render import camera_rig, frame, triangle_soup
        pa, pb = build(prog, cfg), build(nf, cfg)
        ga = sorted(dict.fromkeys(f.code for f in check(pa, prog, cfg)))
        gb = sorted(dict.fromkeys(f.code for f in check(pb, nf, cfg)))
        row["gates_orig"], row["gates_nf"], row["gate_flip"] = ga, gb, (not ga) != (not gb)
        orbit = cfg["render"]["orbit_views"]
        views = camera_rig(cfg, *frame(triangle_soup(pa)["verts"].reshape(-1, 3)))[:orbit]
        row["iou_vs_clamped"] = mean_iou(silhouettes(pa, views, cfg), silhouettes(pb, views, cfg), orbit)
        nf2, _, counts2 = normalise(nf, cfg)
        row["nf_idempotent"] = (not counts2) and to_dict(nf2) == to_dict(nf)
        row["nf_max_dv_checked"] = counts.get("max_dv")
    return row


def corpus():
    for r in map(json.loads, open(ROOT / "out/gen_pilot/rows.jsonl")):
        y = "yielded" if str(r.get("yielded")) == "True" else "not_yielded"
        yield (f"gen/{y}", f"{r['kind']}/{r['budget']}/{r['preset']}/{r['seed']}",
               (r["kind"], r["budget"], r["preset"], int(r["seed"])))
    for p in sorted((ROOT / "targets/m1v2").glob("[0-9]*.yaml")):
        yield ("the45", p.stem, str(p.relative_to(ROOT)))
    for p in sorted((ROOT / "examples").glob("*.yaml")):
        yield ("the7", p.stem, str(p.relative_to(ROOT)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    assert os.environ.get("PYTHONHASHSEED") == "0", "PYTHONHASHSEED=0 is required (D44(11))"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = list(corpus())
    t0 = time.time()
    with Pool(a.jobs) as pool:
        rows = pool.map(job, items, chunksize=8)
    with gzip.open(out / "rows.jsonl.gz", "wt") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")

    def group_of(r):
        if r["src"].startswith("gen"):
            return f"{r['src']}/{r['name'].split('/')[0]}"
        return r["src"]

    summary = defaultdict(lambda: {"programs": 0, "gen_error": 0, "build_error": 0, "with_event": 0,
                                   "ops": Counter(), "events": Counter(), "nf_cases": Counter(),
                                   "nf_not_identical": 0, "nf_not_identical_unrounded": 0,
                                   "nf_faces_differ": 0, "nf_max_dv": 0.0, "nf_not_clean": 0, "nf_not_idempotent": 0,
                                   "nf_error": Counter(), "gate_flip": 0, "gates_fail_orig": 0, "gates_fail_nf": 0,
                                   "max_abs_diou": 0.0})
    for r in rows:
        for g in {group_of(r), r["src"]}:
            s = summary[g]
            s["programs"] += 1
            if "gen_error" in r:
                s["gen_error"] += 1
                continue
            if "build_error" in r:
                s["build_error"] += 1
                continue
            s["ops"].update(r["ops"])
            if r["events"]:
                s["with_event"] += 1
                for kind, what, _, _ in r["events"]:
                    s["events"][f"{kind}:{what}"] += 1
                if "nf_error" in r:
                    s["nf_error"][r["nf_error"]] += 1
                    continue
                s["nf_cases"].update({k: v for k, v in r["nf_counts"].items() if k != "max_dv"})
                s["gate_flip"] += r["gate_flip"]
                s["gates_fail_orig"] += bool(r["gates_orig"])
                s["gates_fail_nf"] += bool(r["gates_nf"])
                s["max_abs_diou"] = max(s["max_abs_diou"], abs(1.0 - r["iou_vs_clamped"]))
                s["nf_not_identical"] += not r["nf_identical"]
                s["nf_not_identical_unrounded"] += (not r["nf_identical"]) and not r["nf_rounded"]
                s["nf_faces_differ"] += not r["nf_same_faces"]
                s["nf_max_dv"] = max(s["nf_max_dv"], r.get("nf_max_dv", 0.0))
                s["nf_not_clean"] += not r["nf_clean"]
                s["nf_not_idempotent"] += not r["nf_idempotent"]
    summary = {k: {kk: dict(vv) if isinstance(vv, Counter) else vv for kk, vv in v.items()}
               for k, v in sorted(summary.items())}
    (out / "census.json").write_text(json.dumps({"programs": len(rows), "wall_s": round(time.time() - t0, 1),
                                                 "summary": summary}, indent=1, sort_keys=True))
    for k, s in summary.items():
        print(f"{k:40s} n {s['programs']:5d} err {s['gen_error']}/{s['build_error']} with_event {s['with_event']:4d} "
              f"ops {s['ops']} events {s['events']} | NF bad: ident {s['nf_not_identical']} clean "
              f"{s['nf_not_clean']} idem {s['nf_not_idempotent']} | unrounded-not-ident {s['nf_not_identical_unrounded']} "
              f"faces-differ {s['nf_faces_differ']} max_dv {s['nf_max_dv']:.2e} | nf_error {s['nf_error']} gate_flip "
              f"{s['gate_flip']} fail orig/nf {s['gates_fail_orig']}/{s['gates_fail_nf']} max|dIoU| {s['max_abs_diou']:.2e}")
    print("wall", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
