"""Prototype: Judge rasterise() via native.raster_keys; byte compare + timing vs torch path."""
import sys, time
import numpy as np, torch
sys.path.insert(0, "/home/arjun/polyzero-m2")
from polyzero.render import raster as R
from polyzero.render.rig import project
from polyzero import native
from polyzero.judge import hidden as H

def rasterise_native(soup, views, res, cfg, dev=None):
    c = cfg["render"]; eps, id_bits = c["edge_eps"], c["id_bits"]; levels = float(2 ** (62 - id_bits))
    tri = soup["verts"]; count, nv = len(tri), len(views)
    px, py, pz = (torch.as_tensor(a.reshape(nv, count, 3), dtype=torch.float32) for a in project(tri.reshape(-1, 3), views, res))
    zlow = pz.amin(dim=(1, 2), keepdim=True)
    zspan = (pz.amax(dim=(1, 2), keepdim=True) - zlow).clamp(min=1e-6)
    buffer = torch.from_numpy(native.raster_keys(px.numpy(), py.numpy(), pz.numpy(), np.full(nv, count, np.int64),
                                                 zlow.numpy(), zspan.numpy(), res, eps, id_bits, levels - 1))
    pixels, inf = res * res, torch.iinfo(torch.int64).max
    empty = buffer == inf
    ids = torch.where(empty, torch.full_like(buffer, -1), buffer & ((1 << id_bits) - 1))
    quant = (buffer >> id_bits).float() / (levels - 1)
    depth = quant.reshape(nv, pixels) * zspan[:, :, 0] + zlow[:, :, 0]
    depth = torch.where(empty.reshape(nv, pixels), torch.full_like(depth, float("inf")), depth)
    return depth.reshape(nv, res, res), ids.reshape(nv, res, res)

if __name__ == "__main__":
    from polyzero.gen import generate
    from polyzero.gen.grammar import config
    from polyzero.kernel import build
    from polyzero.judge.checks import check
    from polyzero.render import triangle_soup
    cfg = config()
    torch_r = R.rasterise
    jobs = [(k, b, p, s) for k, b in [("rocket", "medium"), ("treasure_chest", "small"), ("pine_tree", "small"), ("fence_section", "tiny")] for p in ("plain", "varied", "hard") for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 2)]
    tt = tn = 0.0; same = n = 0
    for j in jobs:
        prog = generate(*j[:3], j[3], cfg); parts = build(prog, cfg)
        H.rasterise = torch_r; t = time.time(); a = [f.code for f in check(parts, prog, cfg)]; tt += time.time() - t
        H.rasterise = rasterise_native; t = time.time(); b = [f.code for f in check(parts, prog, cfg)]; tn += time.time() - t
        # raw raster identity on the hidden views
        soup = triangle_soup(parts); views = H.views_for(soup, cfg)
        d1, i1 = torch_r(soup, views, cfg["hidden"]["res"], cfg); d2, i2 = rasterise_native(soup, views, cfg["hidden"]["res"], cfg)
        eq = torch.equal(d1, d2) and torch.equal(i1, i2) and a == b
        same += eq; n += 1
        if not eq: print("DIFF", j, a, b)
    print(f"n {n} identical {same}  check torch {tt/n:.2f}s  native {tn/n:.2f}s  speedup {tt/max(tn,1e-9):.1f}x")
