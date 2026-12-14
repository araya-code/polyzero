"""D48(2) proof (a)+(c): the vectorised face mask in Mesh.finalize vs the frozen scalar finalize (tests/finalize_old.py).

For every program of the corpus, builds it twice (new kernel / old finalize patched in) without a cache and compares
every part's mesh digest, seams and the error code; while building with the new kernel, every face the mask decides
is re-decided by the scalar check (per-face mask equality); faces left to the scalar fallback are counted.

Corpus: the 7 examples, the 66 m1v2 reference programs (docs/m1_8/ref_cpu16/progs), the H1 gate programs
(docs/m1_8/h1_gate/cpu16_s0/progs), N multi-part perturbations of all of those (every float op parameter of every part
scaled by U(0.85, 1.15), seeded), and optional extra folders (e.g. pilot generator output).
Run: PYTHONPATH=<repo> PYTHONHASHSEED=0 OMP_NUM_THREADS=1 python scripts/finalize_ab.py [--perturb 2000] [--extra DIR ...]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from finalize_old import finalize_old  # noqa: E402
from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.ir import IRError  # noqa: E402
from polyzero.kernel import build  # noqa: E402
from polyzero.kernel.mesh import KernelError, Mesh  # noqa: E402

NEW_FINALIZE, NEW_MASK = Mesh.finalize, Mesh.flat_convex_mask
stats = {"faces_decided": 0, "faces_fallback": 0, "mask_disagree": 0}


def checked_mask(self, tol):
    out = NEW_MASK(self, tol)
    for face, got in zip(self.faces, out):
        if len(face) <= 3 or len(set(face)) != len(face):
            continue
        if got is None:
            stats["faces_fallback"] += 1
            continue
        stats["faces_decided"] += 1
        if got != self.is_flat_and_convex(face, tol):
            stats["mask_disagree"] += 1
    return out


def scale_floats(obj, rng):
    if isinstance(obj, float):
        return obj * float(rng.uniform(0.85, 1.15))
    if isinstance(obj, list):
        return [scale_floats(x, rng) for x in obj]
    if isinstance(obj, dict):
        return {k: (v if k in ("colour", "color", "axis", "count", "segments", "sides") else scale_floats(v, rng))
                for k, v in obj.items()}
    return obj


def perturb(program, seed):
    rng = np.random.default_rng(seed)
    d = ir.to_dict(program)
    for part in d["parts"]:
        part["ops"] = [scale_floats(op, rng) for op in part["ops"]]
    return ir.from_dict(d)


def outcome(program, cfg):
    try:
        return ("ok", [(p.name, p.mesh.digest(), tuple(sorted(p.mesh.seams))) for p in build(program, cfg)])
    except KernelError as e:
        return ("kernel_error", e.code)
    except IRError as e:
        return ("ir_error", str(e)[:80])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--perturb", type=int, default=2000)
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args(argv)
    cfg = load_config()
    base = [(f"examples/{f.stem}", ir.load(f)) for f in sorted((ROOT / "examples").glob("*.yaml"))]
    for folder in ["docs/m1_8/ref_cpu16/progs", "docs/m1_8/h1_gate/cpu16_s0/progs", *a.extra]:
        base += [(f"{folder}/{f.stem}", ir.load(f)) for f in sorted((ROOT / folder).glob("*.yaml"))]
    corpus = list(base)
    for i in range(a.perturb):
        name, prog = base[i % len(base)]
        try:
            corpus.append((f"{name}~{i}", perturb(prog, i)))
        except IRError:
            pass
    print(f"programs {len(corpus)} (base {len(base)})", flush=True)
    mism, kinds, t = [], {}, {"new": 0.0, "old": 0.0}
    for name, prog in corpus:
        Mesh.finalize, Mesh.flat_convex_mask = NEW_FINALIZE, checked_mask
        t0 = time.perf_counter()
        new = outcome(prog, cfg)
        t["new"] += time.perf_counter() - t0
        Mesh.flat_convex_mask = NEW_MASK
        Mesh.finalize = finalize_old
        t0 = time.perf_counter()
        old = outcome(prog, cfg)
        t["old"] += time.perf_counter() - t0
        Mesh.finalize = NEW_FINALIZE
        kinds[old[0]] = kinds.get(old[0], 0) + 1
        if new != old:
            mism.append(name)
            print("MISMATCH", name, old[0], new[0], flush=True)
    res = {"programs": len(corpus), "outcomes": kinds, "mismatches": len(mism), **stats,
           "build_s_new_incl_check": round(t["new"], 2), "build_s_old": round(t["old"], 2)}
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    main()
