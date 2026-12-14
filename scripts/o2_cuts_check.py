"""D52 O2 run 2 equivalence for the shared cuts K1-K4 (o2_log section 4): the new cached build (_build_cached + the
analyse fast path + the marshal part key) against the pre-cut cached branch, which build() still takes for a cache
without `layout` (and _part_key then builds the tuple key). Every harness child (well + watchtower; rules uniform,
empirical, empirical + mask) in sibling order, one long-lived cache per arm as the search uses it, then the 45
(docs/m1_8/ref_cpu16/progs) and the 7 examples through the same caches: the same outcome per program (names,
parents, colours, verts bytes, faces, seams, frame bytes, key, place bytes; or the same error type + code + part +
op index), and analyse(memo) = analyse() (errors and normal form). Exit 1 on any difference. Never reads targets/.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.ir.schema import IRError, Program, to_dict  # noqa: E402
from polyzero.ir.validator import analyse  # noqa: E402
from polyzero.kernel import KernelError, build  # noqa: E402
from polyzero.kernel.build import BuildCache  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def outcome(prog, cfg, cache):
    if not isinstance(prog, Program):
        return ("not a program", type(prog).__name__)
    try:
        parts = build(prog, cfg, cache)
    except (KernelError, IRError) as e:
        return ("error", type(e).__name__, getattr(e, "code", str(e)), getattr(e, "part", None),
                getattr(e, "op_index", None))
    return tuple((p.name, p.parent, p.color, p.mesh.verts.tobytes(), tuple(p.mesh.faces), frozenset(p.mesh.seams),
                  p.frame.tobytes(), p.key, None if p.place is None else p.place.tobytes()) for p in parts)


def old_cache(cfg, native):
    c = BuildCache(cfg, prefix=True, native=native)
    del c.layout  # the pre-cut cached branch and the tuple part key
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", choices=["off", "scalar", "rust"], default="off")
    ap.add_argument("--out", default="out/o2/cuts_check.json")
    a = ap.parse_args()
    native = False if a.native == "off" else a.native
    cfg = load_config()
    R = _load("raster_check")
    new, old = BuildCache(cfg, prefix=True, native=native), old_cache(cfg, native)
    memo = {}
    stats = {"programs": 0, "built": 0, "errors": 0, "differ": 0, "analyse_differ": 0, "examples": []}
    t0 = time.time()

    def check(prog, where):
        stats["programs"] += 1
        x, y = outcome(prog, cfg, old), outcome(prog, cfg, new)
        if x != y:
            stats["differ"] += 1
            if len(stats["examples"]) < 10:
                stats["examples"].append(where)
        stats["built" if x and x[0] != "error" and x[0] != "not a program" else "errors"] += 1
        if isinstance(prog, Program):
            p, q = analyse(prog, cfg), analyse(prog, cfg, memo)
            if p[0] != q[0] or (p[1] is not None and to_dict(p[1]) != to_dict(q[1])):
                stats["analyse_differ"] += 1
                if len(stats["examples"]) < 10:
                    stats["examples"].append("analyse " + where)

    for rule, mask in (("uniform", False), ("empirical", False), ("empirical", True)):
        for m, sets in R.harness_sets(rule, mask, ["well", "watchtower"], cfg).items():
            for t, progs in sets:
                for i, prog in enumerate(progs):
                    check(prog, f"{rule}{'+mask' if mask else ''}/{m}/t{t}/{i}")
        print(rule, mask, "done", round(time.time() - t0, 1), "s", stats["programs"], flush=True)
    for path in sorted((ROOT / "docs/m1_8/ref_cpu16/progs").glob("*.yaml")) + sorted((ROOT / "examples").glob("*.yaml")):
        check(ir.load(path), path.stem)
    print("the 45 + 7 done", round(time.time() - t0, 1), "s", flush=True)
    stats["native"] = a.native
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))
    sys.exit(1 if stats["differ"] or stats["analyse_differ"] else 0)


if __name__ == "__main__":
    main()
