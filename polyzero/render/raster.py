"""PyTorch hard-edge rasteriser (works on ROCm and CPU): dense edge functions, z-buffer by min.

Every triangle is tested against every pixel in chunks. For the M1 meshes (at most 10k triangles)
that is plenty fast and has no dependency beyond torch.
"""
import sys
from pathlib import Path

import numpy as np
import torch

from . import raster_np  # noqa: F401  (re-exported for callers that want the CPU oracle)
from .rig import project


def device(prefer="cuda"):
    return torch.device(prefer if prefer == "cpu" or torch.cuda.is_available() else "cpu")


# D52 9(i) exception (advisor 15 Dec, docs/m2/step6/dataset_throughput.md): the bucket loop may run natively
# (polyzero.native.raster_keys, the same key buffer byte for byte) for the build_dataset_v0 candidate gate checks
# ONLY. "torch" is the reference and the default; "both" runs native and torch, compares the raw buffers and returns
# torch's (any difference raises RasterMismatch). Every other caller is refused (set_backend).
BACKENDS = ("torch", "native", "both")
_BACKEND = "torch"
STATS = {"native": 0, "both": 0}


class RasterMismatch(RuntimeError):
    """native and torch raster buffers differ: the run that saw it is void."""


def _caller_ok():
    from ..gen.judge_fast import report_caller
    main = getattr(sys.modules.get("__main__"), "__file__", None)
    p = Path(main).resolve() if main else None
    # the dataset builder and its pre-run byte-equivalence evidence script (ruling Q1)
    return report_caller() or (p is not None and p.name in ("build_dataset_v0.py", "raster_judge_equiv.py")
                               and p.parent.name == "scripts")


def backend():
    return _BACKEND


def set_backend(name):
    """Select the raster backend of this process. Leaving "torch" is allowed only in scripts/build_dataset_v0.py and
    only with a valid native library (no silent fallback)."""
    global _BACKEND
    if name not in BACKENDS:
        raise ValueError(f"raster backend {name!r} not in {BACKENDS}")
    if name != "torch":
        if not _caller_ok():
            raise PermissionError("the native raster backend is for scripts/build_dataset_v0.py candidates only "
                                  "(D52 9(i) exception)")
        from .. import native
        if native.lib() is None:
            raise RuntimeError(f"native raster unavailable: {native.why_not()}")
    _BACKEND = name


def _native_keys(px, py, pz, zlow, zspan, nv, count, res, eps, id_bits, levels):
    from .. import native
    return torch.from_numpy(native.raster_keys(px.numpy(), py.numpy(), pz.numpy(), np.full(nv, count, np.int64),
                                               zlow.numpy(), zspan.numpy(), res, eps, id_bits, levels - 1))


def rasterise(soup, views, res, cfg, dev=None):
    """-> depth (V,res,res) float32 (inf = empty), tri (V,res,res) int64 (-1 = empty), on `dev`.
    The backend (set_backend) only changes how the key buffer is filled, never its bytes."""
    if _BACKEND == "torch":
        return _rasterise_torch(soup, views, res, cfg, dev)
    dev = dev or device()
    if dev.type != "cpu":
        raise RuntimeError("the native raster backend runs on the CPU only (hide the GPU)")
    out = _rasterise_torch(soup, views, res, cfg, dev, keys=_native_keys)
    STATS["native"] += 1
    if _BACKEND == "both":
        ref = _rasterise_torch(soup, views, res, cfg, dev)
        if not (torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1])):
            raise RasterMismatch(f"native != torch raster ({len(soup['verts'])} triangles, {len(views)} views, {res} px)")
        STATS["both"] += 1
        return ref
    return out


def _rasterise_torch(soup, views, res, cfg, dev=None, keys=None):
    """The reference raster (keys=None); keys = a function filling the same key buffer natively.

    Triangles are bucketed by the size of their pixel bounding box; each bucket tests a small
    window per triangle and writes the nearest hit with one scatter-min on a packed
    (quantised depth, triangle id) key.
    """
    dev = dev or device()
    sizes = list(cfg["render"]["bucket_sizes"])
    if any(type(v) is not int or v <= 0 for v in sizes) or any(b <= a for a, b in zip(sizes, sizes[1:])):
        raise ValueError(f"render.bucket_sizes must be strictly increasing positive integers: {sizes}")
    tri = soup["verts"]
    count, nv = len(tri), len(views)
    px, py, pz = (torch.as_tensor(a.reshape(nv, count, 3), dtype=torch.float32, device=dev)
                  for a in project(tri.reshape(-1, 3), views, res))
    c = cfg["render"]
    eps, id_bits = c["edge_eps"], c["id_bits"]
    levels = float(2 ** (62 - id_bits))
    zlow = pz.amin(dim=(1, 2), keepdim=True)
    zspan = (pz.amax(dim=(1, 2), keepdim=True) - zlow).clamp(min=1e-6)
    pixels = res * res
    inf = torch.iinfo(torch.int64).max
    if keys is not None:
        buffer = keys(px, py, pz, zlow, zspan, nv, count, res, eps, id_bits, levels)
        return _unpack(buffer, zlow, zspan, nv, res, id_bits, levels)
    buffer = torch.full((nv * pixels,), inf, dtype=torch.int64, device=dev)

    x0 = (px.amin(dim=2) - 0.5).floor().clamp(min=0)
    x1 = (px.amax(dim=2) - 0.5).ceil().clamp(max=res - 1)
    y0 = (py.amin(dim=2) - 0.5).floor().clamp(min=0)
    y1 = (py.amax(dim=2) - 0.5).ceil().clamp(max=res - 1)
    size = torch.maximum(x1 - x0, y1 - y0) + 1
    area = (px[..., 1] - px[..., 0]) * (py[..., 2] - py[..., 0]) \
        - (px[..., 2] - px[..., 0]) * (py[..., 1] - py[..., 0])
    drawn = (size > 0) & (x1 >= x0) & (y1 >= y0) & (area.abs() >= eps)
    low_size = 0
    for window in list(c["bucket_sizes"]) + [res]:
        window = min(window, res)
        pick = drawn & (size > low_size) & (size <= window)
        low_size = window
        views_i, tris_i = pick.nonzero(as_tuple=True)
        if not len(views_i):
            continue
        step = max(1, int(c["chunk_elements"] // (window * window)))
        offsets = torch.arange(window, device=dev)
        for s0 in range(0, len(views_i), step):
            v, t = views_i[s0:s0 + step], tris_i[s0:s0 + step]
            x, y, z, ar = px[v, t], py[v, t], pz[v, t], area[v, t]
            gx = x0[v, t][:, None, None] + offsets[None, None, :]       # (n, 1, W)
            gy = y0[v, t][:, None, None] + offsets[None, :, None]       # (n, W, 1)
            ok = (gx <= x1[v, t][:, None, None]) & (gy <= y1[v, t][:, None, None])
            cx, cy = gx + 0.5, gy + 0.5

            def edge(i, j):
                return (x[:, j, None, None] - x[:, i, None, None]) * (cy - y[:, i, None, None]) \
                    - (y[:, j, None, None] - y[:, i, None, None]) * (cx - x[:, i, None, None])
            w0, w1, w2 = edge(1, 2), edge(2, 0), edge(0, 1)
            sign = torch.where(ar > 0, 1.0, -1.0)[:, None, None]
            hit = ok & (w0 * sign >= 0) & (w1 * sign >= 0) & (w2 * sign >= 0)
            # D44(10): depth/key only on covered pixels (same per-pixel ops in the same order as the old window-wide
            # formula, so byte-identical output; tests/raster_old.py is the oracle). ~2x faster rasterise.
            hn, hy, hx = hit.nonzero(as_tuple=True)
            if not len(hn):
                continue
            vh = v[hn]
            depth = (w0[hn, hy, hx] * z[hn, 0] + w1[hn, hy, hx] * z[hn, 1] + w2[hn, hy, hx] * z[hn, 2]) / ar[hn]
            quant = (((depth - zlow[vh, 0, 0]) / zspan[vh, 0, 0]).clamp(0, 1) * (levels - 1)).long()
            key = (quant << id_bits) | t[hn]
            flat = vh * pixels + gy[hn, hy, 0].long() * res + gx[hn, 0, hx].long()
            buffer.scatter_reduce_(0, flat, key, reduce="amin", include_self=True)
    return _unpack(buffer, zlow, zspan, nv, res, id_bits, levels)


def _unpack(buffer, zlow, zspan, nv, res, id_bits, levels):
    pixels, inf = res * res, torch.iinfo(torch.int64).max
    empty = buffer == inf
    ids = torch.where(empty, torch.full_like(buffer, -1), buffer & ((1 << id_bits) - 1))
    quant = (buffer >> id_bits).float() / (levels - 1)
    depth = quant.reshape(nv, pixels) * zspan[:, :, 0] + zlow[:, :, 0]
    depth = torch.where(empty.reshape(nv, pixels), torch.full_like(depth, float("inf")), depth)
    return depth.reshape(nv, res, res), ids.reshape(nv, res, res)


def channels(soup, depth, tri, dev=None):
    """Silhouette, part-ID, colour index and normal images from the triangle-ID image."""
    dev = depth.device
    hit = tri >= 0
    safe = tri.clamp(min=0)
    part = torch.as_tensor(soup["part"], device=dev)[safe]
    colour = torch.as_tensor(soup["colour"], device=dev)[safe]
    normal = torch.as_tensor(soup["normal"], dtype=torch.float32, device=dev)[safe]
    return {"silhouette": hit, "depth": depth, "tri": tri,
            "part": torch.where(hit, part, torch.full_like(part, -1)),
            "colour": torch.where(hit, colour, torch.full_like(colour, -1)),
            "normal": normal * hit[..., None]}
