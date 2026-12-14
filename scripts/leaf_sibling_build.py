"""D50 protocol amendment: the leaf's build miss under step 8's real sibling pattern (child = parent + one codec token).

For each model, its own actions_v1 token stream is cut at EVERY position t; the parent is tokens[:t]; 16 children =
the real next token + 15 alternatives drawn by a fixed rule (seed = position) from the token kinds the grammar allows
there, each field resampled uniformly over its classes (categorical shapes from the model's own tokens); fewer if fewer
are distinct. Positions are walked in order (the real child at t is the parent at t+1); one cache per program, no
pre-warming. A prefix is valued as step 8 would: a part still open (no POSE yet) sits at the world origin (POSE 0; the
pose is outside the cache key either way); a PART with no PRIM yet adds no geometry. Kernel/IR errors are paid misses.

Two passes per model over the same children: old BuildCache vs BuildCache(prefix=True); every child's outcome must
be byte-identical (else exit 1). Reports ms per child by position class, prefix reuse, part-cache hits, peak RAM.
"""
import argparse
import copy
import json
import random
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.ir.schema import IRError  # noqa: E402
from polyzero.kernel import build  # noqa: E402
from polyzero.kernel.build import BuildCache  # noqa: E402
from polyzero.kernel.mesh import KernelError  # noqa: E402
from polyzero.model.actions import DEFAULTS, Q, decode, encode  # noqa: E402

AFTER = {"BEGIN": ["PART"], "POSE": ["PART", "END"], "PART": ["PRIM"], "PRIM": ["PRE", "OP", "ARRAY", "MIRROR_OP", "POSE"],
         "PRE": ["OP", "ARRAY", "MIRROR_OP", "POSE"], "OP": ["OP", "ARRAY", "MIRROR_OP", "POSE"],
         "ARRAY": ["OP", "ARRAY", "MIRROR_OP", "POSE"], "MIRROR_OP": ["OP", "ARRAY", "MIRROR_OP", "POSE"]}
ROT = round(360 / DEFAULTS["rotate_step_deg"])


def classify(kind):
    return {"PART": "new_part", "PRIM": "new_part", "END": "end", "POSE": "pose"}.get(kind, "next_op")


def resample(tok, rng, n_parts, palette):
    """Same shape, every binned/class field uniform over its classes (residual 0)."""
    t = copy.deepcopy(tok)
    for k, v in list(t.items()):
        if k == "size":
            t[k] = [(rng.randrange(DEFAULTS["size_bins"]), 0.0) for _ in v]
        elif k in ("translate", "offset"):
            t[k] = [(rng.randrange(DEFAULTS["translate_bins"]), 0.0) for _ in v]
        elif k == "rotate":
            t[k] = [(rng.randrange(ROT), 0.0) for _ in v]
        elif isinstance(v, dict) and "bin" in v:
            t[k] = {"sign": 1, "bin": (rng.randrange(DEFAULTS["length_bins"]), 0.0)}
        elif k in ("factor", "position"):
            t[k] = (rng.randrange(DEFAULTS["unit_bins"]), 0.0)
        elif k == "parent":
            t[k] = rng.choice([None] + list(range(n_parts))) if n_parts else None
        elif k == "colour":
            t[k] = rng.randrange(max(1, len(palette)))
        elif k == "mirror" and tok["t"] == "PART":
            t[k] = rng.choice(["none", "x", "y"])
    return t


def alternatives(tokens, t, shapes, rng):
    real = tokens[t]
    prev = tokens[t - 1]["t"]
    n_parts = sum(1 for x in tokens[:t] if x["t"] == "PART")
    out, seen = [real], {json.dumps(real, sort_keys=True)}
    kinds = AFTER[prev]
    tries = 0
    while len(out) < 16 and tries < 400:
        tries += 1
        kind = rng.choice(kinds)
        if kind == "END":
            cand = {"t": "END"}
        else:
            pool = shapes.get(kind)
            if not pool:
                continue
            cand = resample(rng.choice(pool), rng, n_parts, tokens[0]["palette"])
        key = json.dumps(cand, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(cand)
    return out


def complete(prefix, q):
    """The program step 8 values for a token prefix (see module doc)."""
    toks = list(prefix)
    if toks[-1]["t"] == "END":
        return toks
    if toks[-1]["t"] == "PART":
        toks = toks[:-1]
    if toks[-1]["t"] not in ("BEGIN", "POSE"):  # a part is open: put it at its parent's frame (world = parent frame)
        toks.append({"t": "POSE", "translate": q.vlin([0.0, 0.0, 0.0]), "rotate": [q.rot(0.0)] * 3})
    return toks + [{"t": "END"}]


def program_of(toks, cfg):
    if len(toks) == 2:
        return None
    try:
        return decode(toks, cfg)
    except Exception as e:  # an alternative the grammar shape allows but decode rejects: a paid miss with no build
        return e


def outcome(prog, cfg, cache):
    if prog is None:
        return ("empty",)
    if isinstance(prog, Exception):
        return ("decode_error", type(prog).__name__)
    try:
        parts = build(prog, cfg, cache)
    except (KernelError, IRError) as e:
        return ("error", type(e).__name__, getattr(e, "code", str(e)), getattr(e, "part", None), getattr(e, "op_index", None))
    return tuple((p.name, p.key, p.mesh.verts.tobytes(), tuple(p.mesh.faces), p.frame.tobytes(),
                  None if p.place is None else p.place.tobytes()) for p in parts)


def run(name, cfg, prefix, children_of):
    cache = BuildCache(cfg, prefix=prefix)
    hits = {"part_hit": 0, "part_miss": 0}
    orig_get = cache.get

    def get(key):
        h = orig_get(key)
        hits["part_hit" if h is not None else "part_miss"] += 1
        return h
    cache.get = get
    ms, outs = defaultdict(list), []
    reuse = defaultdict(lambda: [0, 0])
    for cls, progs in children_of:
        for prog in progs:
            r0 = (cache.prefix.reused, cache.prefix.replayed) if prefix else (0, 0)
            t0 = time.perf_counter()
            out = outcome(prog, cfg, cache)
            ms[cls].append((time.perf_counter() - t0) * 1e3)
            outs.append(out)
            if prefix:
                reuse[cls][0] += cache.prefix.reused - r0[0]
                reuse[cls][1] += cache.prefix.replayed - r0[1]
    return ms, outs, hits, dict(reuse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["well", "watchtower"])
    ap.add_argument("--out", default="out/m2/leaf_sibling_build.json")
    a = ap.parse_args()
    cfg = load_config()
    streams = {m: encode(ir.load(ROOT / "examples" / f"{m}.yaml"), cfg) for m in a.models}
    shapes = defaultdict(list)
    for toks in streams.values():
        for x in toks:
            if x["t"] not in ("BEGIN", "END"):
                shapes[x["t"]].append(x)
    report, bad = {}, 0
    for m, toks in streams.items():
        q = Q(toks[0]["D"])
        children_of = []
        for t in range(1, len(toks)):
            rng = random.Random(t)
            kids = alternatives(toks, t, shapes, rng)
            children_of.append((classify(toks[t]["t"]),
                                [program_of(complete(toks[:t] + [k], q), cfg) for k in kids]))
        old_ms, old_out, old_hits, _ = run(m, cfg, False, children_of)
        new_ms, new_out, new_hits, reuse = run(m, cfg, True, children_of)
        diff = sum(1 for x, y in zip(old_out, new_out) if x != y)
        bad += diff
        row = {"tokens": len(toks), "children": len(old_out), "not_identical": diff,
               "errors": sum(1 for o in old_out if o and o[0] in ("error", "decode_error")),
               "old_part_cache": old_hits, "new_part_cache": new_hits, "classes": {}}
        for cls in sorted(old_ms):
            o, n = old_ms[cls], new_ms[cls]
            row["classes"][cls] = {"children": len(o), "old_ms": round(sum(o) / len(o), 3), "new_ms": round(sum(n) / len(n), 3),
                                   "ops_reused": reuse.get(cls, [0, 0])[0], "ops_replayed": reuse.get(cls, [0, 0])[1]}
        allo = [v for x in old_ms.values() for v in x]
        alln = [v for x in new_ms.values() for v in x]
        row["old_ms_per_child"] = round(sum(allo) / len(allo), 3)
        row["new_ms_per_child"] = round(sum(alln) / len(alln), 3)
        report[m] = row
        print(m, json.dumps(row), flush=True)
    report["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1))
    print("peak_rss_mb", report["peak_rss_mb"], "not_identical", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
