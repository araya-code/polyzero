"""Report-only: generator pilot programs (seeds 0..N-1 per cell) judged by hidden_failures under the judge of the
tree on PYTHONPATH (wip/m2-judge-v1 with polyzero/gen copied in, untracked). Counts + max values per cell."""
import json, sys
from collections import Counter
from multiprocessing import Pool
from polyzero.config import load_config
from polyzero.gen import generate, registry, GenError
from polyzero.kernel import build
from polyzero.judge.hidden import hidden_failures, measure

N = int(sys.argv[1])
CFG = load_config()

def one(job):
    kind, budget, preset, seed = job
    try:
        parts = build(generate(kind, budget, preset, seed, CFG), CFG)
    except GenError:
        return job, None, None
    m = measure(parts, CFG)
    return job, sorted({f.code for f in hidden_failures(parts, CFG)}), (m["shell"], m["coincident_shell"], m["enclosed_area"])

if __name__ == "__main__":
    jobs = [(k, b, p, s) for k, spec in registry().items() for b in spec.BUDGETS for p in ("plain", "varied", "hard") for s in range(N)]
    cells = {}
    with Pool(4) as pool:
        for (k, b, p, s), codes, vals in pool.imap_unordered(one, jobs, chunksize=4):
            c = cells.setdefault((k, b, p), {"n": 0, "gen_err": 0, "fail": Counter(), "max": [0, 0, 0]})
            c["n"] += 1
            if codes is None:
                c["gen_err"] += 1; continue
            c["fail"].update(codes); c["max"] = [max(a, v) for a, v in zip(c["max"], vals)]
    tot = Counter()
    for (k, b, p), c in sorted(cells.items()):
        tot.update(c["fail"])
        print(f"{k:15s} {b:6s} {p:6s} n {c['n']:3d} gen_err {c['gen_err']} fails {dict(c['fail']) or '-'} max shell {c['max'][0]:.3f} C {c['max'][1]:.3f} N {c['max'][2]:.3f}")
    print("TOTAL", sum(c["n"] for c in cells.values()), dict(tot))
