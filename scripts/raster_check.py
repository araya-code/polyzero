"""D52 O2 raster-keys condition (advisor 15 Dec, Q1): the Rust key buffer (polyzero.native.raster_keys) must give the
torch leaf raster byte for byte on EVERY harness child (well + watchtower; rules uniform, empirical, empirical + mask)
and on the 45 (docs/m1_8/ref_cpu16/progs), at the harness res / views. Checks rasterise_many(native=True) against
rasterise_many(native=False): depth and triangle-id tensors torch.equal, per sibling set as the leaf stacks them (K
children of one cut, padded to the largest), for (a) each child's changed (open) part soup = the leaf input and (b) each
child's whole soup. Exit 1 on any mismatch. Search-harness check only; never reads targets/.
"""
import argparse
import hashlib
import importlib.util
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from polyzero import ir, native  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.kernel import KernelError, build  # noqa: E402
from polyzero.kernel.build import BuildCache  # noqa: E402
from polyzero.render import camera_rig, frame, triangle_soup  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


L = _load("leaf_sibling_build")
S = _load("nano_spike_v1")
MIRROR_TAG = S.MIRROR_TAG if hasattr(S, "MIRROR_TAG") else ".mirror_"


def compare(soups, views, res, cfg, stats, label):
    """rasterise_many native vs torch on one stacked batch (chunks of 16 = the leaf's K)."""
    for s0 in range(0, len(soups), 16):
        batch = [sp for sp in soups[s0:s0 + 16] if len(sp["verts"])]
        if not batch:
            continue
        a = S.rasterise_many(batch, views, res, cfg, stacked=True, native=False)
        b = S.rasterise_many(batch, views, res, cfg, stacked=True, native=True)
        same = all(torch.equal(x, y) for x, y in zip(a, b))
        stats[label]["batches"] += 1
        stats[label]["soups"] += len(batch)
        if not same:
            stats[label]["mismatch"] += 1


def parts_soups(parts):
    """(whole soup, {source part name: that part's soup incl. its mirror copies})"""
    soup = triangle_soup(parts)
    base = np.array([parts[i].name.partition(MIRROR_TAG)[0] for i in soup["part"]])
    return soup, {n: S.sub(soup, base == n) for n in dict.fromkeys(base.tolist())}


def harness_sets(rule, mask, models, cfg):
    """Per model: [(cut t, [child programs])], built exactly as leaf_sibling_build.main builds children_of."""
    streams = {m: L.encode(ir.load(ROOT / "examples" / f"{m}.yaml"), cfg) for m in models}
    shapes = defaultdict(list)
    for toks in streams.values():
        for x in toks:
            if x["t"] not in ("BEGIN", "END"):
                shapes[x["t"]].append(x)
    emp = None
    if rule == "empirical":
        raw = (ROOT / "docs/m2/stop_c/token_field_hist.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == "d3e64fd39dd05b89425c96bd24acc786462a65c8304689d5b022def9e44deb29"
        emp = L.Empirical(json.loads(raw), shapes)
    out = {}
    for m, toks in streams.items():
        q = L.Q(toks[0]["D"])
        masker = L.Masker(cfg) if mask else None
        sets = []
        for t in range(1, len(toks)):
            rng = random.Random(t)
            if masker is not None:
                masker.at(toks, t, q)
            kids = L.alternatives(toks, t, shapes, rng, emp, masker)
            progs = [L.program_of(L.complete(toks[:t] + [k], q), cfg) for k in kids]
            if masker is not None:
                seen, kept = set(), []
                for prog in progs:
                    key = repr(L.to_dict(prog)) if isinstance(prog, L.Program) else repr(prog)
                    if key not in seen:
                        seen.add(key)
                        kept.append(prog)
                progs = kept
            sets.append((t, progs))
        out[m] = sets
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--views", type=int, nargs="+", default=[4, 6])
    ap.add_argument("--out", default="out/o2/raster_check.json")
    a = ap.parse_args()
    if native.lib() is None:
        sys.exit(f"native library refused: {native.why_not()}")
    torch.set_num_threads(4)
    cfg = load_config()
    stats = defaultdict(lambda: {"batches": 0, "soups": 0, "mismatch": 0})
    t0 = time.time()
    for rule, mask in (("uniform", False), ("empirical", False), ("empirical", True)):
        tag = rule + ("+mask" if mask else "")
        for m, sets in harness_sets(rule, mask, ["well", "watchtower"], cfg).items():
            cache = BuildCache(cfg, prefix=True)
            for t, progs in sets:
                changed, whole = [], []
                for prog in progs:
                    if not isinstance(prog, L.Program):
                        continue
                    try:
                        parts = build(prog, cfg, cache)
                    except (KernelError, L.IRError):
                        continue
                    soup, by_part = parts_soups(parts)
                    whole.append(soup)
                    changed.extend(by_part.values())  # every part's soup: a superset of the leaf's changed part
                if not whole:
                    continue
                views_all = camera_rig(cfg, *frame(np.concatenate([w["verts"].reshape(-1, 3) for w in whole])))
                for vn in a.views:
                    compare(changed, views_all[:vn], a.res, cfg, stats, f"{tag}/{m}/changed/v{vn}")
                    compare(whole, views_all[:vn], a.res, cfg, stats, f"{tag}/{m}/whole/v{vn}")
        print(tag, "done", round(time.time() - t0, 1), "s", flush=True)
    progs45 = sorted((ROOT / "docs/m1_8/ref_cpu16/progs").glob("*_s0.yaml"))
    for path in progs45:
        prog = ir.load(path)
        try:
            parts = build(prog, cfg)
        except (KernelError, L.IRError):
            stats["45/build_error"]["soups"] += 1
            continue
        soup, by_part = parts_soups(parts)
        views_all = camera_rig(cfg, *frame(soup["verts"].reshape(-1, 3)))
        for vn in a.views:
            compare(list(by_part.values()), views_all[:vn], a.res, cfg, stats, f"45/parts/v{vn}")
            compare([soup], views_all[:vn], a.res, cfg, stats, f"45/whole/v{vn}")
    print("the 45 done", len(progs45), "programs", round(time.time() - t0, 1), "s", flush=True)
    total = sum(v["mismatch"] for v in stats.values())
    report = {"res": a.res, "views": a.views, "programs_45": len(progs45), "stats": dict(stats),
              "mismatch_batches": total, "provenance": native.provenance()}
    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(ROOT / a.out).write_text(json.dumps(report, indent=1))
    for k, v in sorted(stats.items()):
        print(k, v)
    print("mismatch_batches", total)
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
