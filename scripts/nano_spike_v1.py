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
        (k, v), = prim.items()
        v = dict(v)
        v["size"] = [s * (1 + k / 1e4) for s in v.get("size", [1.0, 1.0, 1.0])]
        last["ops"] = [{k: v}] + list(last["ops"][1:])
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


class LeafHead(nn.Module):
    """Value-only leaf head: queries (summary + new part + child canvas tokens) attend to the cached parent states."""

    def __init__(self, d, heads, layers=2):
        super().__init__()
        layer = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.value = nn.Linear(d, 1)

    def forward(self, q, memory, mem_pad):
        return self.value(self.dec(q, memory, memory_key_padding_mask=mem_pad)[:, 0])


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
    a = ap.parse_args()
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

    res = 64
    for path in exs:
        for preset in a.presets:
            d, layers, heads = PRESETS[preset]
            for vn in (6, 4):
                r = render[(path.stem, res, vn)]
                build_s = r.get("build_ops_change") or r.get("build_pose_change") or 0.0  # a new part = a miss
                for grid in (8, 4):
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
                                    hd = timed(lambda: hm(q, mem, pad), a.reps)
                                child = over + (cnn + hd) / k
                                per_valued = child + trunk / k
                                emit({"kind": "prefix_head", "example": path.stem, "preset": preset, "views": vn,
                                      "grid": grid, "beam": beam, "children": k, "dtype": hk,
                                      "trunk_per_expansion_s": round(trunk, 5), "canvas_s": round(cnn, 5),
                                      "head_s": round(hd, 5), "overhead_s": round(over, 6),
                                      "expansions_per_s": round(1 / trunk, 1),
                                      "valued_children_per_s": round(1 / child, 1),
                                      "e2e_valued_per_s_at_k": round(1 / per_valued, 1),
                                      "head_params": n_params(head)})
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
