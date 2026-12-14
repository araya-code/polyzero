"""Byte-identity guard for kernel speed work (D50 rule 2: decisions and outputs must not change).

Fingerprints = sha256 of every build outcome (verts bytes, faces, frames, errors) for:
  the 7 examples, every 3rd yielded pilot program (regenerated), and every sibling child of well + watchtower under
  both D50 sampling rules (scripts/leaf_sibling_build.py), built without a cache and with BuildCache(prefix=True).
  --write FILE   record;   --check FILE   recompute and compare (exit 1 on any difference, listing the first ones).
"""
import argparse
import ast
import gzip
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import leaf_sibling_build as L  # noqa: E402
from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.gen import generate  # noqa: E402
from polyzero.kernel.build import BuildCache  # noqa: E402
from polyzero.model.actions import Q, encode  # noqa: E402


def digest(out):
    return hashlib.sha256(repr(out).encode()).hexdigest()[:24]


def items(cfg):
    for p in sorted((ROOT / "examples").glob("*.yaml")):
        yield f"ex/{p.stem}", ir.load(p)
    rows = []
    for r in map(json.loads, gzip.open(ROOT / "docs/m2/gen_pilot/rows.jsonl.gz", "rt")):
        if str(r.get("yielded")) == "True":
            rows.append(r)
    for r in rows[::3]:
        yield f"gen/{r['kind']}/{r['budget']}/{r['preset']}/{r['seed']}", generate(r["kind"], r["budget"], r["preset"], int(r["seed"]), cfg)
    streams = {m: encode(ir.load(ROOT / "examples" / f"{m}.yaml"), cfg) for m in ("well", "watchtower")}
    shapes = defaultdict(list)
    for toks in streams.values():
        for x in toks:
            if x["t"] not in ("BEGIN", "END"):
                shapes[x["t"]].append(x)
    emp = L.Empirical(json.loads((ROOT / "docs/m2/stop_c/token_field_hist.json").read_bytes()), shapes)
    for rule, e in (("uniform", None), ("empirical", emp)):
        for m, toks in streams.items():
            q = Q(toks[0]["D"])
            for t in range(1, len(toks)):
                for j, k in enumerate(L.alternatives(toks, t, shapes, random.Random(t), e)):
                    yield f"sib/{rule}/{m}/{t}/{j}", L.program_of(L.complete(toks[:t] + [k], q), cfg)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write")
    g.add_argument("--check")
    ap.add_argument("--native", action="store_true",
                    help="D52 O2: build with the native finalize hook (polyzero.native); must match the reference")
    a = ap.parse_args()
    cfg = load_config()
    if a.native:
        import importlib
        from polyzero import native
        if native.lib() is None:
            sys.exit("--native: the native library is not built (native/: cargo build --release) or is disabled")
        importlib.import_module("polyzero.kernel.build")._native_finalize = native.finalize_check
    got, cache = {}, None
    for name, prog in items(cfg):
        if name.startswith("sib/") and name.endswith("/1/0"):
            cache = BuildCache(cfg, prefix=True)  # one cache per program walk
        plain = L.outcome(prog, cfg, None)
        cached = L.outcome(prog, cfg, cache) if name.startswith("sib/") else plain
        got[name] = digest(plain) + ":" + digest(cached)
    if a.write:
        Path(a.write).write_text(json.dumps(got, indent=0, sort_keys=True))
        print("wrote", len(got), "fingerprints")
        return
    ref = json.loads(Path(a.check).read_text())
    bad = [k for k in ref if got.get(k) != ref[k]] + [k for k in got if k not in ref]
    print("checked", len(ref), "differ", len(bad), bad[:10])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
