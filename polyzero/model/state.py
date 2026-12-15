"""Training / search state of the brain (step-7 advisor review Q2, change 5): ONE function each for the data
precompute and the step-8 search.

  commit(state, meshes, views, cfg)         one part composited over the state (strictly nearer wins): THE leaf rule
  state_canvas(parts, centre, radius, cfg)  committed (posed) parts only, the fold of commit -> uint8 (views, res,
                                            res): palette colour index + 1, 0 = background; framed on the TARGET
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


def empty_state(cfg):
    """(depth (V,R,R) float32, inf = empty; colour (V,R,R) uint8, 0 = background)."""
    c = cfg["model"]["canvas"]
    shape = (len(c["views"]), c["res"], c["res"])
    return np.full(shape, np.inf, np.float32), np.zeros(shape, np.uint8)


def commit(state, meshes, views, cfg):
    """The canvas after committing one part (its posed meshes + mirror twins): that part's own raster composited over
    `state`, its pixel kept where strictly nearer (a tie keeps what is there). THE leaf rule: the precompute and the
    step-8 search both fold this function in part order, so their canvases are the same bytes."""
    depth, colour = state
    if not meshes:
        return depth, colour
    soup = triangle_soup(meshes)
    d, tri = rasterise(soup, views, cfg["model"]["canvas"]["res"], cfg, CPU)
    d, tri = d.numpy(), tri.numpy()
    pal = np.asarray(soup["colour"], np.int64)
    near = (tri >= 0) & (d < depth)
    depth, colour = depth.copy(), colour.copy()
    depth[near] = d[near]
    colour[near] = (pal[tri[near]] + 1).astype(np.uint8)
    return depth, colour


def fold(parts, centre, radius, cfg):
    """commit() over `parts` grouped by part (first appearance order) from the empty state -> (depth, colour)."""
    views = canvas_views(cfg, centre, radius)
    groups = {}
    for m in parts:
        groups.setdefault(m.name.split(".mirror_")[0], []).append(m)
    state = empty_state(cfg)
    for ms in groups.values():
        state = commit(state, ms, views, cfg)
    return state


def state_canvas(parts, centre, radius, cfg):
    """uint8 (V,R,R) colour + 1 of the committed `parts` (the fold of commit; the target = the fold of all parts)."""
    return fold(parts, centre, radius, cfg)[1]


def full_canvas(parts, centre, radius, cfg):
    """Report only: one raster of all `parts` (the judge-style render), to count fold-vs-full mismatches."""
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


def build_prefix(program, cfg, cache):
    """Search builds must give the reference features byte for byte. BuildCache factors poses out
    and composes them with the parent before moving vertices, changing float64 rounding. With an xform,
    keep the native op arm and the op-prefix cache, but apply the transforms in reference order."""
    if cache is not None and any(op.kind == "xform" for part in program.parts for op in part.ops):
        return build(program, cfg, native=cache.native, prefix=cache.prefix)
    return build(program, cfg, cache)


def open_part_features(part, ops, d, palette, budget, cfg, cache=None):
    """(N_IN,) features of the open part with `ops` emitted so far (prim first, no POSE), in its own local frame.
    cache: a kernel BuildCache (search: its native arm builds; the same bytes by D52 O2)."""
    f = np.zeros(N_IN)
    f[48] = 1.0
    p = Part(part.name, list(ops), None, part.color, 0, part.mirror)
    prog = Program("open", 1, list(palette), budget, [p])
    try:
        built = build_prefix(prog, cfg, cache)
    except (KernelError, ValueError):
        f[49] = 1.0
        return f
    g, _, _ = part_features(prog, built, centre=np.zeros(3), d=d)
    g[0, 48] = 1.0
    return g[0]
