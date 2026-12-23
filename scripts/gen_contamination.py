"""M2 step 6 contamination filter (advisor 15 Dec, item 10; D40 distinctness exactly; D45 R7 isolation).

A generated program is contaminated by a reference prop when max(cross(ref, prog), cross(prog, ref)) >= .80
(heldout.cross: one soup scaled to the other's bounding sphere, rendered in the other's rig, the first orbit_views
views at judge.res, mean_iou) or when its width-NF canonical hash equals the reference's.

Stage A (cheap, approximate): every program and every reference rendered ONCE in its own rig (the rig is orthographic
and depends only on (centre, radius), so "b scaled to a's sphere, in a's rig" = b in its own rig up to float
rounding); silhouettes bit-packed; IoU by popcount. Stage B (exact): every pair with A >= .80 - delta is decided by the
exact batched path (rasterise_many, native raster; = heldout.cross both ways, byte-checked). delta is calibrated by
--calibrate (advisor: >= 20k random pairs + all pairs with A >= .6 against the 45 + 7; require max |A - exact| <= .015,
else run exact-only).

Programs: --programs FILE.jsonl (rows with kind, budget, preset, seed) or --gen KIND:BUDGET:PRESET:SEED0:N (repeatable).
Filtering: --workers N renders generated programs in parallel when N > 1 (default 1).
References:
  --refs seen        the 45 (targets/m1v2) + the 7 examples. Writes per-program rows (best IoU + ref name) and per-kind
                     counts: these sets are seen (D40) and may be read.
  --refs held --folders targets/h1 targets/h2
                     ARJUN RUNS THIS (Claude never opens targets/h1|h2, D45 R7). Prints ONLY per-family counts
                     (dropped / checked, by generator family). Writes, without printing: --drop FILE (program ids to drop,
                     consumed mechanically by the dataset builder, never displayed), and --sealed FILE (per-kind counts and,
                     per held set family, the histogram of each held prop's nearest generated program IoU, advisor item 9);
                     prints the sealed file's sha256. Never prints a prop name, a per-prop value or a per-kind count.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import random
import sys
import time
import zlib
from collections import defaultdict
from contextlib import closing
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.gen import generate, registry  # noqa: E402
from polyzero.judge.soft import mean_iou  # noqa: E402
from polyzero.kernel import build  # noqa: E402
from polyzero.kernel import width_nf  # noqa: E402
from polyzero.render import camera_rig, frame, triangle_soup  # noqa: E402
from polyzero.bench.m1_targets import normalised  # noqa: E402

BAR = 0.80
SET_META = ("difficulty", "families")
EXACT_BATCH = 32


def spike():
    import nano_spike_v1  # rasterise_many (native raster keys kept, o2_log 3a; byte-checked vs torch)
    return nano_spike_v1


class Ctx:
    def __init__(self, cfg):
        self.cfg, self.res, self.orbit = cfg, cfg["judge"]["res"], cfg["render"]["orbit_views"]
        self.S = spike()

    def sils(self, soups, views):
        """Silhouettes (orbit views) of soups in ONE rig, batched by 32."""
        out = []
        for i in range(0, len(soups), EXACT_BATCH):
            out += [(t >= 0).numpy() for _, t in self.S.rasterise_many(
                soups[i:i + EXACT_BATCH], views[:self.orbit], self.res, self.cfg, native=True)]
        return out

    def geometry(self, program):
        soup = triangle_soup(build(program, self.cfg))
        views = camera_rig(self.cfg, *frame(soup["verts"].reshape(-1, 3)))
        return soup, views

    def item(self, program, *, compact=False):
        """Store the packed own-rig silhouettes and width-NF hash, with geometry for full items."""
        soup, views = self.geometry(program)
        sil = self.sils([soup], views)[0]
        nf = width_nf.normalise(program, self.cfg, check=False)[0]
        item = {"packed": pack(sil), "hash": ir.canonical_hash(nf, self.cfg)}
        if compact:
            # Keep the original IR in memory so Stage B can skip the generator's sampling and checks.
            item["program"] = zlib.compress(pickle.dumps(program, protocol=5), level=1)
            return item
        return {"soup": soup, "views": views, "sil": sil, **item}


def pack(sil):
    """(V, res, res) bool -> (V, res*res/64) uint64."""
    b = np.packbits(sil.reshape(sil.shape[0], -1), axis=1)
    return b.view(np.uint64)


def unpack(packed, res):
    """Invert pack with the same bit order, returning (V, res, res) bool."""
    bits = np.unpackbits(packed.view(np.uint8), axis=1, count=res * res)
    return bits.view(np.bool_).reshape(packed.shape[0], res, res)


def iou_a(P, r):
    """Stage A: P (N, V, W) uint64, r (V, W) -> (N,) mean over views of popcount IoU (as mean_iou)."""
    inter = np.bitwise_count(P & r).sum(-1).astype(np.float64)
    union = np.bitwise_count(P | r).sum(-1).astype(np.float64)
    return (inter / np.maximum(union, 1)).mean(-1)


def exact(ctx, progs, refs, pairs, *, compact=False):
    """Stage B: {(i, j): max(cross(ref_j, prog_i), cross(prog_i, ref_j))} for the given pairs, batched both ways."""
    def geometry(i):
        p = progs[i]
        return p["soup"], p["views"]

    if compact:
        # Rebuild geometry only for Stage B candidates and bound the cache even for dense matches.
        @lru_cache(maxsize=EXACT_BATCH)
        def geometry(i):
            # These bytes come only from Ctx.item in this run.
            return ctx.geometry(pickle.loads(zlib.decompress(progs[i]["program"])))

    by_ref, by_prog = defaultdict(list), defaultdict(list)
    for i, j in pairs:
        by_ref[j].append(i)
        by_prog[i].append(j)
    a, b = {}, {}
    for j, ii in by_ref.items():  # program seen in the ref's rig
        r = refs[j]
        for start in range(0, len(ii), EXACT_BATCH):
            batch = ii[start:start + EXACT_BATCH]
            soups = [normalised(geometry(i)[0], r["soup"]) for i in batch]
            for i, s in zip(batch, ctx.sils(soups, r["views"])):
                a[(i, j)] = mean_iou(r["sil"], s, ctx.orbit)
    for i, jj in by_prog.items():  # ref seen in the program's rig
        soup, views = geometry(i)
        sil = unpack(progs[i]["packed"], ctx.res) if compact else progs[i]["sil"]
        for j, s in zip(jj, ctx.sils([normalised(refs[j]["soup"], soup) for j in jj], views)):
            b[(i, j)] = mean_iou(sil, s, ctx.orbit)
    return {k: max(a[k], b[k]) for k in a}


def load_refs(ctx, which, folders):
    """-> [(name, family_or_None, item)]."""
    out = []
    if which == "seen":
        sources = [(ROOT / "targets" / "m1v2", None), (ROOT / "examples", None)]
    else:
        sources = [(Path(f), Path(f) / "families.yaml") for f in folders]
    for folder, fam_file in sources:
        # A held folder may lack families.yaml (targets/h1 has none): its props get family None (sealed histogram label only).
        fams = yaml.safe_load(fam_file.read_text()) if fam_file is not None and fam_file.exists() else {}
        before = len(out)
        for path in sorted(folder.glob("[0-9a-z]*.yaml")):
            if path.stem in SET_META:
                continue
            out.append((f"{folder.name}/{path.stem}", fams.get(path.stem), ctx.item(ir.load(path))))
        if which != "seen" and (not folder.is_dir() or len(out) == before):
            sys.exit(f"held folder missing or empty: {folder}")
    return out


def program_ids(a):
    ids = []
    if a.programs:
        for line in Path(a.programs).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                ids.append((r["kind"], r["budget"], r["preset"], int(r["seed"])))
    for g in a.gen or []:
        k, b, p, s0, n = g.split(":")
        ids += [(k, b, p, s) for s in range(int(s0), int(s0) + int(n))]
    return ids


_worker_ctx = None


def _init_render_worker(cfg):
    global _worker_ctx
    _worker_ctx = Ctx(cfg)


def _render_program(program_id, *, compact=True):
    return _worker_ctx.item(generate(*program_id, _worker_ctx.cfg), compact=compact)


def _render_parallel(cfg, ids, workers, *, compact=True):
    # Spawned children must inherit the limit before importing torch.
    previous = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        with mp.get_context("spawn").Pool(workers, initializer=_init_render_worker, initargs=(cfg,)) as pool:
            yield from pool.imap(partial(_render_program, compact=compact), ids, chunksize=8)
    finally:
        if previous is None:
            del os.environ["OMP_NUM_THREADS"]
        else:
            os.environ["OMP_NUM_THREADS"] = previous


def run(ctx, ids, refs, delta, log=partial(print, flush=True), *, workers=1, compact=True):
    """-> per program: (best IoU, ref index or None, by) with by in {"hash", "iou", None}; plus stage counts."""
    progs = []
    t0 = time.time()
    if workers == 1:
        items = (ctx.item(generate(*program_id, ctx.cfg), compact=compact) for program_id in ids)
    else:
        items = _render_parallel(ctx.cfg, ids, workers, compact=compact)
    with closing(items):
        for n, item in enumerate(items, 1):
            progs.append(item)
            if n % 2000 == 0:
                log(f"rendered {n}/{len(ids)} {time.time() - t0:.0f}s")
    P = np.stack([p["packed"] for p in progs])
    R = [r[2] for r in refs]
    best = np.zeros(len(progs))
    arg = np.full(len(progs), -1)
    by = [None] * len(progs)
    pairs = []
    for j, r in enumerate(R):
        a = np.concatenate([iou_a(P[c:c + 4096], r["packed"]) for c in range(0, len(P), 4096)])
        for i in np.where(a >= BAR - delta)[0]:
            pairs.append((int(i), j))
    del P
    log(f"stage A: {len(progs)} x {len(R)} pairs, {len(pairs)} to the exact stage, {time.time() - t0:.0f}s")
    ex = exact(ctx, progs, R, pairs, compact=compact)
    for (i, j), v in ex.items():
        if v > best[i]:
            best[i], arg[i] = v, j
    for i, p in enumerate(progs):
        if best[i] >= BAR:
            by[i] = "iou"
        for j, r in enumerate(R):
            if p["hash"] == r["hash"]:
                by[i], arg[i] = "hash", j
    log(f"stage B: {len(ex)} exact pairs, {time.time() - t0:.0f}s")
    return progs, best, arg, by, len(pairs)


def calibrate(ctx, a):
    """advisor: >= 20k random pairs + every pair with A >= .6 against the 45 + 7: max |A - exact|."""
    refs = load_refs(ctx, "seen", [])
    ids = program_ids(a)
    progs = [ctx.item(generate(k, b, p, s, ctx.cfg)) for k, b, p, s in ids]
    P = np.stack([p["packed"] for p in progs])
    A = np.stack([iou_a(P, r[2]["packed"]) for r in refs], axis=1)  # (N, refs)
    rng = random.Random(0)
    allp = [(i, j) for i in range(len(progs)) for j in range(len(refs))]
    pairs = set(rng.sample(allp, min(a.random_pairs, len(allp))))
    pairs |= {(int(i), int(j)) for i, j in zip(*np.where(A >= 0.6))}
    ex = exact(ctx, progs, [r[2] for r in refs], sorted(pairs))
    d = np.array([abs(A[i, j] - v) for (i, j), v in ex.items()])
    hi = [(i, j) for (i, j) in ex if A[i, j] >= 0.6]
    out = {"programs": len(progs), "refs": len(refs), "pairs": len(ex), "pairs_A_ge_.6": len(hi),
           "max_abs_diff": float(d.max()), "p99_abs_diff": float(np.quantile(d, .99)),
           "max_abs_diff_A_ge_.6": float(max((abs(A[i, j] - ex[(i, j)]) for i, j in hi), default=0.0)),
           "exact_ge_.80_missed_at_delta_.03": int(sum(1 for (i, j), v in ex.items() if v >= BAR and A[i, j] < BAR - .03)),
           "bar_ok (<= .015)": bool(d.max() <= 0.015)}
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", choices=["seen", "held"], default="seen")
    ap.add_argument("--folders", nargs="*", default=[])
    ap.add_argument("--programs")
    ap.add_argument("--gen", action="append")
    ap.add_argument("--workers", type=int, default=1, help="generated-program rendering processes for filtering (default: 1)")
    ap.add_argument("--delta", type=float, default=0.03)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--random-pairs", type=int, default=20000)
    ap.add_argument("--out", help="seen: per-program rows + per-kind counts (JSON); calibrate: the result")
    ap.add_argument("--drop", help="held: program ids to drop (never printed)")
    ap.add_argument("--sealed", help="held: per-kind counts + nearest-IoU histograms (never printed)")
    a = ap.parse_args()
    if a.workers < 1:
        ap.error("--workers must be at least 1")
    ctx = Ctx(load_config())
    if a.calibrate:
        return calibrate(ctx, a)
    ids = program_ids(a)
    fam_of = {k: m.FAMILY for k, m in registry().items()}
    if a.refs == "seen":
        refs = load_refs(ctx, "seen", [])
        progs, best, arg, by, npairs = run(ctx, ids, refs, a.delta, workers=a.workers)
        rows = [{"kind": k, "budget": b, "preset": p, "seed": s, "best": round(float(best[i]), 4),
                 "ref": refs[arg[i]][0] if arg[i] >= 0 else None, "drop": by[i]} for i, (k, b, p, s) in enumerate(ids)]
        per = defaultdict(lambda: [0, 0])
        for r in rows:
            per[r["kind"]][0] += 1
            per[r["kind"]][1] += r["drop"] is not None
        out = {"refs": "seen (45 + 7)", "delta": a.delta, "stage_b_pairs": npairs,
               "per_kind": {k: {"checked": c, "dropped": d, "share": round(d / c, 4)} for k, (c, d) in sorted(per.items())},
               "rows": rows}
        for k, v in out["per_kind"].items():
            print(k, v)
        if a.out:
            Path(a.out).write_text(json.dumps(out))
        return
    # held: Arjun runs this; print family-level counts only
    if not (a.folders and a.drop and a.sealed):
        sys.exit("--refs held needs --folders, --drop and --sealed")
    refs = load_refs(ctx, "held", a.folders)
    progs, best, arg, by, npairs = run(ctx, ids, refs, a.delta, log=lambda m: None, workers=a.workers)
    fam = defaultdict(lambda: [0, 0])
    kind = defaultdict(lambda: [0, 0])
    drop = []
    for i, (k, b, p, s) in enumerate(ids):
        fam[fam_of[k]][0] += 1
        kind[k][0] += 1
        if by[i] is not None:
            fam[fam_of[k]][1] += 1
            kind[k][1] += 1
            drop.append({"kind": k, "budget": b, "preset": p, "seed": s})
    # advisor item 9: per held set family, each held prop's nearest generated program (exact where stage B ran,
    # else the stage-A value), as a histogram; sealed.
    P = np.stack([p["packed"] for p in progs])
    near = defaultdict(list)
    for j, (name, f, r) in enumerate(refs):
        a_best = float(np.concatenate([iou_a(P[c:c + 4096], r["packed"]) for c in range(0, len(P), 4096)]).max())
        near[f"{name.split('/')[0]}:{f}"].append(a_best)
    edges = [0, .5, .6, .7, .75, .8, .85, .9, 1.01]
    hist = {g: np.histogram(v, bins=edges)[0].tolist() for g, v in sorted(near.items())}
    Path(a.drop).write_text("".join(json.dumps(d) + "\n" for d in drop))
    sealed = {"bins": edges, "nearest_hist_by_held_family": hist,
              "per_kind": {k: {"checked": c, "dropped": d} for k, (c, d) in sorted(kind.items())}}
    Path(a.sealed).write_text(json.dumps(sealed, sort_keys=True))
    print("held refs:", len(refs), "programs:", len(ids))
    for f, (c, d) in sorted(fam.items()):
        print(f"  generator family {f:22s} checked {c:6d}  dropped {d:5d}")
    print("drop list:", a.drop, "(not printed)")
    print("sealed:", a.sealed, "sha256", hashlib.sha256(Path(a.sealed).read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
