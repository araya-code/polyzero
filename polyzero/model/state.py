"""Training / search state of the brain (step-7 advisor review Q2, change 5): ONE function each for the data
precompute and the step-8 search.

  state_canvas(parts, centre, radius, cfg)  committed (posed) parts only -> uint8 (views, res, res): palette colour
                                            index + 1, 0 = background; model.canvas views, framed on the TARGET
  committed(built, names)                   the built parts (with mirror twins) of the committed part names
  open_part_features(part, ops, d, cfg)     the open part (PART..before POSE) built in its own local frame:
                                            part_features + the open flag (slot 48); slot 49 = does not build yet
Children inside a part reuse the parent's canvas; only POSE children are rendered (the step-8 leaf rule, declared
with D52's amendment before step 8). The canvas uses the torch reference raster on CPU (R4).
"""
import numpy as np
import torch

from ..ir.schema import Part, Program
from ..kernel import build
from ..kernel.mesh import KernelError
from ..render import triangle_soup
from ..render.raster import rasterise
from .canvas import canvas_views
from .part_features import N_IN, part_features

CPU = torch.device("cpu")


def committed(built, names):
    keep = set(names)
    return [m for m in built if m.name.split(".mirror_")[0] in keep]


def state_canvas(parts, centre, radius, cfg):
    c = cfg["model"]["canvas"]
    views = canvas_views(cfg, centre, radius)
    out = np.zeros((len(views), c["res"], c["res"]), np.uint8)
    if not parts:
        return out
    soup = triangle_soup(parts)
    _, tri = rasterise(soup, views, c["res"], cfg, CPU)
    tri = tri.numpy()
    colour = np.asarray(soup["colour"], np.int64)
    hit = tri >= 0
    out[hit] = (colour[tri[hit]] + 1).astype(np.uint8)
    return out


def open_part_features(part, ops, d, palette, budget, cfg):
    """(N_IN,) features of the open part with `ops` emitted so far (prim first, no POSE), in its own local frame."""
    f = np.zeros(N_IN)
    f[48] = 1.0
    p = Part(part.name, list(ops), None, part.color, 0, part.mirror)
    prog = Program("open", 1, list(palette), budget, [p])
    try:
        built = build(prog, cfg)
    except (KernelError, ValueError):
        f[49] = 1.0
        return f
    g, _, _ = part_features(prog, built, centre=np.zeros(3), d=d)
    g[0, 48] = 1.0
    return g[0]
