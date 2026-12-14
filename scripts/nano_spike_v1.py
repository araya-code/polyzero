"""M2 step 3, spike v1: where the leaf time goes and what the STOP C options buy (docs/m2/nano_spike_v0.md;
advisor 14 Dec: APPROVE WITH CHANGES, applied).
  CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= python scripts/nano_spike_v1.py --threads 4
Random weights, CPU only, idle machine only (D44(4) CPU-4 method). Writes a FRESH --out each run (rows carry run_id).

Leaf pipeline assumptions measured here (to be written into the leaf-pipeline spec at STOP C):
  * APPEND-ONLY leaves: actions_v1 appends parts in part_order and edits only the newest part, so the committed
    parts' depth/colour buffers can be cached per node and only the in-progress part + its mirror twins (incl. axes
    inherited from mirrored parents) is rasterised and composited. Modify/delete, or a pose change on a part with
    children, need a full re-render (timed as "rasterise_all").
  * The candidate is always rendered in the TARGET's camera rig (fixed framing), never re-framed to itself; the spike
    frames on the program itself, which is fine for timing only.
  * Canvas reads only RGB + difference, so compositing colour (and depth for occlusion) is enough.
  * Exactness: the full raster breaks depth ties by a packed (quantised depth, global triangle id) key; a composite of
    separate rasters on `d < depth` can differ on ties and on depth quantisation (per-raster depth span). The mismatch
    pixel count vs a full raster is reported; if non-zero, training renders must use the identical incremental path.
Rows (per example: well + the largest-by-tris of examples/ and the m1v2 reference programs; never targets/h1|h2):
  (1) breakdown: kernel build (BuildCache warm; pose-only change of the newest part = cache hit; ops change = miss),
      triangle_soup, rasterise all, channels, RGB + difference, part encode (STUB: the real D30-digest part features
      are not measured);
  (2) incremental render of the changed set (part + twins) for every source part (the action-weighted mean over a
      build, since every part is appended once) and the max; composite mismatch vs the full raster; memory per
      cached node state;
  (3) full-network variants (nano5/nano10; views 6/4; canvas grid 8/4), fp32 with and without the MHA fast path,
      and int8 (fast path off, same kernels as fp32-off) for the best config;
  (4) shared prefix: an expansion = one trunk pass for the parent (timed at batch = beam width B: parents batched),
      giving its policy; each of K children gets a VALUE-ONLY leaf head (2 decoder layers over the cached parent
      states) + its canvas CNN. Reported separately: expansions/s, valued children/s, and the e2e rate per valued
      child at K children per expansion. A head-scored child needs its own trunk pass when it is expanded.
Report only: the STOP C ruling (advisor + Arjun) picks the design and re-derives the leaf/s target (DECISIONS);
nothing here changes default.yaml."""
import argparse
import json
import os
import platform
import statistics
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.kernel import build  # noqa: E402
from polyzero.kernel.build import BuildCache  # noqa: E402
from polyzero.model.brain import PRESETS, PolyBrain, example_inputs, n_params  # noqa: E402
from polyzero.render import camera_rig, channels, frame, rasterise, triangle_soup  # noqa: E402

TARGET = 400.0
MIRROR_TAG = ".mirror_"


def timed(fn, reps, warm=3):
    for _ in range(warm):
        fn()
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


class NoFastPath(nn.Module):
    """Runs a module with the MHA fast path off (process-global flag: spike only, not thread-safe)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, *x):
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            return self.m(*x)
        finally:
            torch.backends.mha.set_fastpath_enabled(True)


def sub(soup, idx):
    return {k: v[idx] for k, v in soup.items()}


def examples(cfg):
    """well + the largest program by triangle count among examples/ and the m1v2 reference programs."""
    pool = sorted((ROOT / "examples").glob("*.yaml")) + sorted((ROOT / "docs/m1_8/ref_cpu16/progs").glob("*.yaml"))
    tris = {p: len(triangle_soup(build(ir.load(p), cfg))["verts"]) for p in pool}
    return [ROOT / "examples" / "well.yaml", max(tris, key=tris.get)]


def perturbed(program, pose_only, k=1):
    """The program with its last part changed: pose only (cache hit) or its prim size scaled by 1 + k/1e4 (a new
    size each k, so a warm cache misses on that part only)."""
    d = ir.to_dict(program)
    last = d["parts"][-1]
    if pose_only:
        last["ops"] = list(last["ops"]) + [{"xform": {"translate": [0.0013, 0.0, 0.0]}}]
    else:
        prim = dict(last["ops"][0])
        (kind, v), = prim.items()
        v = dict(v)
        v["size"] = [s * (1 + k / 1e4) for s in v.get("size", [1.0, 1.0, 1.0])]
        last["ops"] = [{kind: v}] + list(last["ops"][1:])
    return ir.from_dict(d)


def render_rows(cfg, path, res, views_n, reps):
    p = ir.load(path)
    parts = build(p, cfg)
    soup = triangle_soup(parts)
    views = camera_rig(cfg, *frame(soup["verts"].reshape(-1, 3)))[:views_n]
    pal = torch.rand(max(len(p.palette), 1), 3)
    target = torch.rand(views_n, res, res, 3)
    depth, tri = rasterise(soup, views, res, cfg)
    ch = channels(soup, depth, tri)
    col = ch["colour"].clamp(min=0).cpu()
    out = {"example": path.stem, "tris": int(len(soup["verts"])), "parts": len(parts), "source_parts": len(p.parts),
           "rasterise_all": timed(lambda: rasterise(soup, views, res, cfg), reps),
           "channels": timed(lambda: channels(soup, depth, tri), reps),
           "triangle_soup": timed(lambda: triangle_soup(parts), reps)}
    cache = BuildCache(cfg)
    build(p, cfg, cache)
    counter = iter(range(1, 10 ** 6))
    for tag, pose_only in (("build_pose_change", True), ("build_ops_change", False)):
        try:
            q = perturbed(p, True)
            build(q, cfg, cache)
            if pose_only:
                out[tag] = timed(lambda: build(q, cfg, cache), reps)
            else:  # includes building the perturbed Program (to_dict/from_dict), a small over-count
                out[tag] = timed(lambda: build(perturbed(p, False, next(counter)), cfg, cache), reps)
        except Exception as e:  # noqa: BLE001  (a perturbation the validator refuses: report, do not stop)
            out[tag] = None
            out[tag + "_error"] = str(e)[:200]

    def rgbdiff():
        rgb = pal[col]
        torch.cat([rgb, rgb - target], -1)

    out["rgb_diff"] = timed(rgbdiff, reps)
    base = np.array([parts[i].name.partition(MIRROR_TAG)[0] for i in soup["part"]])
    inc, worst, mism = [], 0.0, 0
    for sp in p.parts:
        changed = base == sp.name
        if not changed.any():
            continue
        one, rest = sub(soup, changed), sub(soup, ~changed)
        d_rest, t_rest = rasterise(rest, views, res, cfg) if (~changed).any() else (None, None)
        c_rest = channels(rest, d_rest, t_rest)["colour"] if d_rest is not None else None

        def step():
            d, t = rasterise(one, views, res, cfg)
            c = channels(one, d, t)
            if d_rest is not None:
                closer = d < d_rest
                return torch.where(closer, d, d_rest), torch.where(closer, c["colour"], c_rest)
            return d, c["colour"]

        sec = timed(step, max(3, reps // 4), warm=1)
        inc.append(sec)
        worst = max(worst, sec)
        _, colour = step()
        mism += int((colour != ch["colour"]).sum())
    out["incremental_mean"] = float(np.mean(inc))
    out["incremental_max"] = worst
    out["composite_mismatch_pixels_total"] = mism
    out["composite_pixels_per_check"] = int(views_n * res * res)
    out["composite_checks"] = len(inc)
    out["cache_bytes_per_node"] = int(views_n * res * res * (4 + 1))  # float32 depth + uint8 colour index
    return out


def rasterise_many(soups, views, res, cfg, stacked=False, native=False):
    """SPIKE ONLY (advisor option 10): the K children of one expansion in ONE rasterise call. Same per-pixel maths as
    polyzero/render/raster.py rasterise() per child (projection, per-(child, view) depth span, local triangle ids,
    bucket windows; scatter-amin is order-independent), so the output must equal K separate calls byte for byte:
    checked by batched_rows(). Returns [(depth (V,res,res), tri (V,res,res))] per child."""
    from polyzero.render.rig import project
    dev = torch.device("cpu")
    c = cfg["render"]
    eps, id_bits = c["edge_eps"], c["id_bits"]
    levels = float(2 ** (62 - id_bits))
    k, nv = len(soups), len(views)
    counts = [len(sp["verts"]) for sp in soups]
    n = max(counts)  # v2: each child projects only its own triangles, padded to the largest child (linear in K)
    proj = [[np.zeros((nv, n, 3), np.float32) for _ in range(3)] for _ in range(k)]
    for i, sp in enumerate(soups):
        for a, b in zip(proj[i], project(sp["verts"].reshape(-1, 3), views, res)):
            a[:, :counts[i]] = b.reshape(nv, counts[i], 3)
    px, py, pz = (torch.as_tensor(np.concatenate([proj[i][j] for i in range(k)])) for j in range(3))  # (k*nv, n, 3)
    mine = (torch.arange(n)[None, :] < torch.as_tensor(np.repeat(counts, nv))[:, None])  # (k*nv, n): real, not padding
    big = torch.tensor(float("inf"))
    zlow = torch.where(mine[..., None], pz, big).amin(dim=(1, 2), keepdim=True)
    zspan = (torch.where(mine[..., None], pz, -big).amax(dim=(1, 2), keepdim=True) - zlow).clamp(min=1e-6)
    pixels, inf = res * res, torch.iinfo(torch.int64).max
    m = k * nv
    if native:  # D52 O2 prototype: the bucket loop in Rust (polyzero/native.py), same key buffer byte for byte;
        # native="scalar": the pure-Python control arm (polyzero/kernel/scalar_arm.py), same contract
        if native == "scalar":
            from polyzero.kernel import scalar_arm as _native
        else:
            from polyzero import native as _native
        buffer = torch.from_numpy(_native.raster_keys(px.numpy(), py.numpy(), pz.numpy(), np.repeat(counts, nv),
                                                      zlow.numpy(), zspan.numpy(), res, eps, id_bits, levels - 1))
        return _unpack(buffer, zlow, zspan, k, nv, m, res, id_bits, levels, stacked)
    buffer = torch.full((m * pixels,), inf, dtype=torch.int64)
    x0 = (px.amin(dim=2) - 0.5).floor().clamp(min=0)
    x1 = (px.amax(dim=2) - 0.5).ceil().clamp(max=res - 1)
    y0 = (py.amin(dim=2) - 0.5).floor().clamp(min=0)
    y1 = (py.amax(dim=2) - 0.5).ceil().clamp(max=res - 1)
    size = torch.maximum(x1 - x0, y1 - y0) + 1
    area = (px[..., 1] - px[..., 0]) * (py[..., 2] - py[..., 0]) - (px[..., 2] - px[..., 0]) * (py[..., 1] - py[..., 0])
    drawn = mine & (size > 0) & (x1 >= x0) & (y1 >= y0) & (area.abs() >= eps)
    low_size = 0
    for window in list(c["bucket_sizes"]) + [res]:
        window = min(window, res)
        pick = drawn & (size > low_size) & (size <= window)
        low_size = window
        views_i, tris_i = pick.nonzero(as_tuple=True)
        if not len(views_i):
            continue
        step = max(1, int(c["chunk_elements"] // (window * window)))
        offsets = torch.arange(window)
        for s0 in range(0, len(views_i), step):
            v, t = views_i[s0:s0 + step], tris_i[s0:s0 + step]
            x, y, z, ar = px[v, t], py[v, t], pz[v, t], area[v, t]
            gx = x0[v, t][:, None, None] + offsets[None, None, :]
            gy = y0[v, t][:, None, None] + offsets[None, :, None]
            ok = (gx <= x1[v, t][:, None, None]) & (gy <= y1[v, t][:, None, None])
            cx, cy = gx + 0.5, gy + 0.5

            def edge(i, j):
                return (x[:, j, None, None] - x[:, i, None, None]) * (cy - y[:, i, None, None]) \
                    - (y[:, j, None, None] - y[:, i, None, None]) * (cx - x[:, i, None, None])
            w0, w1, w2 = edge(1, 2), edge(2, 0), edge(0, 1)
            sign = torch.where(ar > 0, 1.0, -1.0)[:, None, None]
            hit = ok & (w0 * sign >= 0) & (w1 * sign >= 0) & (w2 * sign >= 0)
            hn, hy, hx = hit.nonzero(as_tuple=True)
            if not len(hn):
                continue
            vh = v[hn]
            depth = (w0[hn, hy, hx] * z[hn, 0] + w1[hn, hy, hx] * z[hn, 1] + w2[hn, hy, hx] * z[hn, 2]) / ar[hn]
            quant = (((depth - zlow[vh, 0, 0]) / zspan[vh, 0, 0]).clamp(0, 1) * (levels - 1)).long()
            key = (quant << id_bits) | t[hn]
            flat = vh * pixels + gy[hn, hy, 0].long() * res + gx[hn, 0, hx].long()
            buffer.scatter_reduce_(0, flat, key, reduce="amin", include_self=True)
    return _unpack(buffer, zlow, zspan, k, nv, m, res, id_bits, levels, stacked)


def _unpack(buffer, zlow, zspan, k, nv, m, res, id_bits, levels, stacked):
    pixels, inf = res * res, torch.iinfo(torch.int64).max
    empty = buffer == inf
    ids = torch.where(empty, torch.full_like(buffer, -1), buffer & ((1 << id_bits) - 1))
    quant = (buffer >> id_bits).float() / (levels - 1)
    depth = quant.reshape(m, pixels) * zspan[:, :, 0] + zlow[:, :, 0]
    depth = torch.where(empty.reshape(m, pixels), torch.full_like(depth, float("inf")), depth)
    depth, ids = depth.reshape(k, nv, res, res), ids.reshape(k, nv, res, res)
    if stacked:
        return depth, ids
    return [(depth[i], ids[i]) for i in range(k)]


def batched_rows(cfg, path, res, views_n, ks, reps):
    """K children = K single changed sets (part + twins) of the example, cycled; per-child calls vs one batched call;
    byte equality of depth and triangle ids."""
    p = ir.load(path)
    parts = build(p, cfg)
    soup = triangle_soup(parts)
    views = camera_rig(cfg, *frame(soup["verts"].reshape(-1, 3)))[:views_n]
    base = np.array([parts[i].name.partition(MIRROR_TAG)[0] for i in soup["part"]])
    sets = [sub(soup, base == sp.name) for sp in p.parts if (base == sp.name).any()]
    rows = []
    for k in ks:
        kids = [sets[i % len(sets)] for i in range(k)]
        one = timed(lambda: [rasterise(c, views, res, cfg, torch.device("cpu")) for c in kids], max(3, reps // 4), 1)
        many = timed(lambda: rasterise_many(kids, views, res, cfg), max(3, reps // 4), 1)
        ref = [rasterise(c, views, res, cfg, torch.device("cpu")) for c in kids]
        got = rasterise_many(kids, views, res, cfg)
        same = all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(ref, got))
        rows.append({"example": path.stem, "res": res, "views": views_n, "children": k,
                     "per_child_calls_s": one, "batched_s": many, "per_child_batched_s": many / k,
                     "byte_identical": same})
    return rows


def leaf_render_rows(cfg, path, res, views_n, ks, reps, v2=False, native=False):
    """D47 leaf render: K children of one expansion, ONE batched rasterise + per-child channels + composite
    against the cached rest-of-model canvas (the parent state); checks the composite colours equal the full raster."""
    p = ir.load(path)
    parts = build(p, cfg)
    soup = triangle_soup(parts)
    views = camera_rig(cfg, *frame(soup["verts"].reshape(-1, 3)))[:views_n]
    full = channels(soup, *rasterise(soup, views, res, cfg))["colour"]
    base = np.array([parts[i].name.partition(MIRROR_TAG)[0] for i in soup["part"]])
    entries = []
    for sp in p.parts:
        changed = base == sp.name
        if not changed.any():
            continue
        one, rest = sub(soup, changed), sub(soup, ~changed)
        if (~changed).any():
            d_rest, t_rest = rasterise(rest, views, res, cfg)
            c_rest = channels(rest, d_rest, t_rest)["colour"]
        else:
            d_rest = c_rest = None
        entries.append((one, d_rest, c_rest))
    rows = []
    for k in ks:
        kids = [entries[i % len(entries)] for i in range(k)]

        def step():
            outs = []
            for (one, d_rest, c_rest), (d, t) in zip(kids, rasterise_many([e[0] for e in kids], views, res, cfg)):
                c = channels(one, d, t)["colour"]
                if d_rest is not None:
                    closer = d < d_rest
                    outs.append(torch.where(closer, c, c_rest))
                else:
                    outs.append(c)
            return outs

        v1 = step
        same_as_v1 = None
        if v2 and all(e[1] is not None for e in kids):
            # D50 leaf round: the leaf needs colour only: ONE colour gather over the K children (tri ids offset into
            # the concatenated colour table) and ONE batched composite against the stacked cached rest canvases.
            table = torch.cat([torch.as_tensor(e[0]["colour"]) for e in kids])
            off = torch.as_tensor(np.cumsum([0] + [len(e[0]["colour"]) for e in kids[:-1]]))[:, None, None, None]
            d_rest_all = torch.stack([e[1] for e in kids])
            c_rest_all = torch.stack([e[2] for e in kids])

            def step(native=native):
                d, t = rasterise_many([e[0] for e in kids], views, res, cfg, stacked=True, native=native)
                hit = t >= 0
                c = torch.where(hit, table[t.clamp(min=0) + off], torch.full_like(t, -1))
                return list(torch.where(d < d_rest_all, c, c_rest_all))

            same_as_v1 = all(torch.equal(a, b) for a, b in zip(step(), v1()))
            if native:  # D52 O2: the native key buffer must give the torch leaf byte for byte (9(iv) elementwise)
                same_as_v1 = same_as_v1 and all(torch.equal(a, b) for a, b in zip(step(), step(False)))
        sec = timed(step, max(3, reps // 4), 1)
        mism = sum(int((c != full).sum()) for c in step())
        rows.append({"example": path.stem, "res": res, "views": views_n, "children": k,
                     "leaf_render_s": sec, "leaf_render_per_child_s": sec / k, "composite_mismatch_pixels": mism,
                     "leaf_render_v2": v2, "v2_equal_v1": same_as_v1, "native_raster": native or "off"})
    return rows


from polyzero.model.leaf import LeafHead  # noqa: E402  (moved to the package for the D50 leaf round; same module)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--presets", nargs="+", default=["nano5", "nano10"])
    ap.add_argument("--parts", type=int, default=48, help="part tokens; examples are reported with their own counts")
    ap.add_argument("--batches", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--children", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--beam", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", default="out/m2/nano_spike_v1.jsonl")
    ap.add_argument("--render-only", action="store_true", help="only the render/build rows (1)-(2)")
    ap.add_argument("--views", type=int, nargs="+", default=[6, 4], help="view counts for the network rows")
    ap.add_argument("--grids", type=int, nargs="+", default=[8, 4], help="canvas grids for the network rows")
    ap.add_argument("--no-batched", action="store_true", help="skip the batched-children raster rows")
    ap.add_argument("--leaf-batched", action="store_true",
                    help="D47 leaf: batched render + composite inside the leaf (replaces the per-child incremental render)")
    ap.add_argument("--leaf-render-v2", action="store_true",
                    help="D50: leaf render gathers colour only, batched over the K children (checked equal to v1)")
    ap.add_argument("--head-shared", action="store_true",
                    help="D50: also time LeafHead.forward_shared (parent memory K/V once per expansion; same function)")
    ap.add_argument("--leaf-arm", choices=["python", "rust", "scalar"], default="python",
                    help="D52 O2: which kernel arm's build (+ mask) ms/child from --leaf-build is charged per child")
    ap.add_argument("--native-raster", choices=["off", "rust", "scalar"], default="off",
                    help="D52 O2: leaf render key buffer in Rust or the pure-Python control arm (v2 only; checked "
                         "byte-identical to torch on every row)")
    ap.add_argument("--leaf-build", default=None,
                    help="D50 amendment: scripts/leaf_sibling_build.py JSON (rule empirical); its new-cache ms/child "
                         "replaces the first-op build miss in the leaf (the first-op miss is still reported)")
    a = ap.parse_args()
    if a.native_raster != "off" and not a.leaf_render_v2:
        raise SystemExit("--native-raster needs --leaf-render-v2 (the v1 leaf has no native path)")
    if torch.cuda.is_available():
        raise SystemExit("refusing: hide the GPU (CUDA/HIP/ROCR_VISIBLE_DEVICES empty); the spike is CPU only")
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    cfg = load_config()
    run_id = uuid.uuid4().hex[:12]
    env = (f"python {platform.python_version()} torch {torch.__version__} threads {torch.get_num_threads()} "
           f"interop {torch.get_num_interop_threads()} {platform.platform()} load {os.getloadavg()[0]:.2f}")
    print(env, "run", run_id, flush=True)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    f = out.open("w")  # fresh file per run

    def emit(row):
        row.update(run_id=run_id, threads=a.threads, env=env)
        rows.append(row)
        f.write(json.dumps(row) + "\n")
        f.flush()

    if a.leaf_arm != "python" or a.native_raster != "off":  # R11: lib sha256, rustc, arm
        from polyzero import native as _nat
        extra = {}
        if a.leaf_arm == "scalar" or a.native_raster == "scalar":  # R11 for the control arm (advisor Q3 (iv))
            from polyzero.kernel import scalar_arm as _sca
            extra = _sca.provenance()
        emit({"kind": "provenance", "leaf_arm": a.leaf_arm, "native_raster": a.native_raster, **_nat.provenance(),
              **extra})

    render = {}
    exs = examples(cfg)
    for path in exs:
        for res in (64, 128):
            for vn in (6, 4):
                r = render_rows(cfg, path, res, vn, a.reps)
                render[(path.stem, res, vn)] = r
                emit({"kind": "render", "res": res, "views": vn, **r})
                print(f"render {path.stem} res {res} views {vn}: " + " ".join(
                    f"{k} {v * 1000:.2f}ms" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()
                    if k != "example"), flush=True)

    for path in ([] if a.no_batched else exs):
        for vn in (6, 4):
            for r in batched_rows(cfg, path, 64, vn, a.children, a.reps):
                emit({"kind": "batched_render", **r})
                print(f"batched {path.stem} v{vn} K {r['children']:2d}: per-child calls {r['per_child_calls_s'] * 1e3:.1f} ms,"
                      f" batched {r['batched_s'] * 1e3:.1f} ms ({r['per_child_batched_s'] * 1e3:.2f} ms/child),"
                      f" byte-identical {r['byte_identical']}", flush=True)

    res = 64
    leafr = {}
    for path in (exs if a.leaf_batched else []):
        for vn in a.views:
            for r in leaf_render_rows(cfg, path, res, vn, a.children, a.reps, a.leaf_render_v2,
                                      {"off": False, "rust": True, "scalar": "scalar"}[a.native_raster]):
                leafr[(path.stem, vn, r["children"])] = r["leaf_render_per_child_s"]
                emit({"kind": "leaf_render", **r})
                print(f"leaf render {path.stem} v{vn} K {r['children']:2d}: {r['leaf_render_per_child_s'] * 1e3:.2f} ms/child"
                      f" (composite mismatches {r['composite_mismatch_pixels']}, v2 {r['leaf_render_v2']},"
                      f" equal to v1 {r['v2_equal_v1']})", flush=True)
    res = 64
    for path in ([] if a.render_only else exs):
        for preset in a.presets:
            d, layers, heads = PRESETS[preset]
            for vn in a.views:
                r = render[(path.stem, res, vn)]
                build_s = r.get("build_ops_change") or r.get("build_pose_change") or 0.0  # a new part = a miss
                first_op_s = build_s
                if a.leaf_build:
                    lb = json.loads(Path(a.leaf_build).read_text())
                    if lb.get("rule") != "empirical":
                        raise SystemExit("--leaf-build must be a rule-empirical leaf_sibling_build run (D50 amendment 2)")
                    row = lb[path.stem]
                    if a.leaf_arm == "python":
                        build_s = row["new_ms_per_child"] / 1e3
                        if lb.get("mask"):  # D52 O1: the decoder's width mask is paid per child too
                            build_s += row["mask"]["mask_ms_per_child"] / 1e3
                    else:  # D52 O2: the kernel arm's masked build + its op_wmax, measured in the same leaf run
                        if lb.get("native") != a.leaf_arm or row["arm"]["arm_not_identical"]:
                            raise SystemExit(f"--leaf-arm {a.leaf_arm}: --leaf-build is not a byte-identical "
                                             f"--native {a.leaf_arm} run")
                        build_s = row["arm"]["arm_ms_per_child"] / 1e3
                        if lb.get("mask"):
                            if row["mask"]["arm_wmax_not_identical"]:
                                raise SystemExit("--leaf-arm: the arm's w_max differs")
                            build_s += row["mask"]["arm_mask_ms_per_child"] / 1e3
                for grid in a.grids:
                    m = PolyBrain(cfg, d, layers, heads, views=vn, res=res, grid=grid).eval()
                    with torch.inference_mode():
                        enc = timed(lambda: m.parts(torch.randn(1, m.parts.n_in)), a.reps)
                    over = r["incremental_mean"] + build_s + r["rgb_diff"] + enc
                    kinds = [("fp32", m), ("fp32_nofast", NoFastPath(m))]
                    if grid == 4 and vn == 4:
                        kinds.append(("int8_nofast", NoFastPath(torch.ao.quantization.quantize_dynamic(
                            m, {nn.Linear}, dtype=torch.qint8))))
                    for batch in a.batches:
                        x = example_inputs(m, batch, a.parts)
                        for kind, mm in kinds:
                            with torch.inference_mode():
                                sec = timed(lambda: mm(*x), a.reps)
                            e2e = 1.0 / (over + sec / batch)
                            emit({"kind": "full", "example": path.stem, "preset": preset, "params": n_params(m),
                                  "views": vn, "grid": grid, "batch": batch, "dtype": kind,
                                  "forward_s": round(sec, 5), "overhead_s": round(over, 6),
                                  "net_leaf_per_s": round(batch / sec, 1), "e2e_leaf_per_s": round(e2e, 1)})
                            print(f"{path.stem} {preset} v{vn} g{grid} b{batch:2d} {kind:11s}: net {batch / sec:7.1f} "
                                  f"e2e {e2e:6.1f} leaf/s (overhead {over * 1000:.2f} ms)", flush=True)
                    head = LeafHead(d, heads).eval()
                    hkinds = [("fp32", head)]
                    if a.head_shared:
                        hkinds.append(("fp32_shared", head))
                    if grid == 4 and vn == 4:
                        hkinds.append(("int8_nofast", NoFastPath(torch.ao.quantization.quantize_dynamic(
                            head, {nn.Linear}, dtype=torch.qint8))))
                    mem_len = 2 + a.parts + grid * grid + m.cond + 8
                    for beam in a.beam:
                        x = example_inputs(m, beam, a.parts)
                        with torch.inference_mode():
                            trunk = timed(lambda: m(*x), a.reps) / beam  # per expansion, parents batched
                        for k in a.children:
                            with torch.inference_mode():
                                q_canvas = torch.randn(k, vn * 6, res, res)
                                cnn = timed(lambda: m.canvas(q_canvas), a.reps)
                            for hk, hm in hkinds:
                                with torch.inference_mode():
                                    mem = torch.randn(1, mem_len, d).expand(k, -1, -1)
                                    pad = torch.zeros(k, mem_len, dtype=torch.bool)
                                    q = torch.randn(k, 2 + grid * grid, d)
                                    if hk == "fp32_shared":  # memory K/V once per expansion, inside the timing
                                        hd = timed(lambda: hm.forward_shared(q, hm.memory_kv(mem[:1])), a.reps)
                                    else:
                                        hd = timed(lambda: hm(q, mem, pad), a.reps)
                                o = over
                                if a.leaf_batched:  # D47 leaf: batched render per child replaces the incremental render
                                    o = over - r["incremental_mean"] + leafr[(path.stem, vn, k)]
                                child = o + (cnn + hd) / k
                                per_valued = child + trunk / k
                                emit({"kind": "prefix_head", "example": path.stem, "preset": preset, "views": vn,
                                      "grid": grid, "beam": beam, "children": k, "dtype": hk,
                                      "trunk_per_expansion_s": round(trunk, 5), "canvas_s": round(cnn, 5),
                                      "head_s": round(hd, 5), "overhead_s": round(o, 6), "leaf_batched": a.leaf_batched,
                                      "expansions_per_s": round(1 / trunk, 1),
                                      "valued_children_per_s": round(1 / child, 1),
                                      "e2e_valued_per_s_at_k": round(1 / per_valued, 1),
                                      "head_params": n_params(head), "build_s": round(build_s, 6),
                                      "build_first_op_s": round(first_op_s, 6), "leaf_build": a.leaf_build,
                                      "leaf_arm": a.leaf_arm, "native_raster": a.native_raster})
                                print(f"{path.stem} {preset} v{vn} g{grid} beam {beam} K {k:2d} {hk:11s}: "
                                      f"expansions {1 / trunk:6.1f}/s valued {1 / child:6.1f}/s "
                                      f"e2e {1 / per_valued:6.1f}/s", flush=True)
    f.close()
    best = {}
    for r in rows:
        if r["kind"] == "full":
            key = ("full", r["example"], r["preset"], r["views"], r["grid"], r["dtype"])
            best[key] = max(best.get(key, 0), r["e2e_leaf_per_s"])
        elif r["kind"] == "prefix_head":
            key = ("prefix", r["example"], r["preset"], r["views"], r["grid"], r["dtype"])
            best[key] = max(best.get(key, 0), r["e2e_valued_per_s_at_k"])
    for key, v in sorted(best.items()):
        print(f"best {key}: {v:.1f}/s {'>= 400 (v0 target, to be re-derived at STOP C)' if v >= TARGET else ''}")


if __name__ == "__main__":
    main()
