"""Empirical actions_v1 token-field distribution of the generator pilot corpus (the training targets a policy imitates).

Regenerates every yielded pilot program (kind, budget, preset, seed), encodes it, and counts:
  next[prev_type][type]            token-type transitions
  shape[type][shape_json]          categorical shape of a token (binned fields blanked)
  bins[type/kind.field][bin]       each binned field's classes, conditioned on token type + op kind (OP kind, ARRAY mode,
                                   PRIM type)
Output: JSON for scripts/leaf_sibling_build.py --rule empirical. Never H1/H2; the 7 examples are not included.
"""
import argparse
import ast
import gzip
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polyzero.config import load_config  # noqa: E402
from polyzero.gen import generate  # noqa: E402
from polyzero.model.actions import encode  # noqa: E402

VEC = ("size", "translate", "offset", "rotate")
UNIT = ("factor", "position")


def blank(tok):
    """(shape json, [(field, bin), ...])"""
    shape, bins = {}, []
    for k, v in tok.items():
        if k in VEC:
            shape[k] = len(v)
            bins += [(k, int(b)) for b, _ in v]
        elif isinstance(v, dict) and "bin" in v:
            shape[k] = "len"
            bins.append((k, int(v["bin"][0])))
        elif k in UNIT:
            shape[k] = "unit"
            bins.append((k, int(v[0])))
        elif k in ("D", "palette", "budget"):
            continue
        else:
            shape[k] = v
    return json.dumps(shape, sort_keys=True), bins


def one(row):
    cfg = load_config()
    toks = encode(generate(row["kind"], row["budget"], row["preset"], int(row["seed"]), cfg), cfg)
    out = []
    for prev, tok in zip(toks, toks[1:]):
        s, b = blank(tok)
        out.append((prev["t"], tok["t"], s, b))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="docs/m2/gen_pilot/rows.jsonl.gz")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="docs/m2/stop_c/token_field_hist.json")
    a = ap.parse_args()
    rows = []
    for r in map(json.loads, gzip.open(a.rows, "rt")):
        codec = r.get("codec") or {}
        codec = codec if isinstance(codec, dict) else ast.literal_eval(codec)  # rows store repr strings
        if str(r.get("yielded")) == "True" and codec.get("ok"):
            rows.append(r)
    nxt, shape, bins = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    with Pool(a.workers) as pool:
        for res in pool.imap_unordered(one, rows, chunksize=16):
            for prev, t, s, b in res:
                nxt[prev][t] += 1
                shape[t][s] += 1
                sub = json.loads(s)
                kind = sub.get("kind") or sub.get("mode") or sub.get("type") or ""
                for f, k in b:
                    bins[f"{t}/{kind}.{f}"][k] += 1
    out = {"programs": len(rows), "next": nxt, "shape": shape, "bins": {k: {str(b): n for b, n in v.items()} for k, v in bins.items()}}
    text = json.dumps(out, indent=0, sort_keys=True)
    Path(a.out).write_text(text)
    import hashlib
    print("sha256", hashlib.sha256(text.encode()).hexdigest())
    print("programs", len(rows), "token types", {k: sum(v.values()) for k, v in shape.items()})


if __name__ == "__main__":
    main()
