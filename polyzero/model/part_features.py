"""Part features for the brain's part tokens (step-7 advisor review change 6; replaces the draft's PCA axes, which are
ambiguous in sign and order). Computed from the built program (data = what is built, R13). One function for
precompute and search; callers cache it by the part's D30 digest (PartMesh.key) where they have one.

Per program part (mirror copies `name.mirror_*` are folded into their part: union geometry + the mirror flag),
N_IN = 64 floats, every length / D (D = the program's built AABB diagonal), positions relative to the AABB centre:
   0-5   world AABB min, max of the part and its twins
   6-8   vertex centroid of the part and its twins
   9-14  world rotation of the part's own frame, 6D (first two columns)
  15-17  local AABB extents of the part (its own frame, exact), twins excluded
  18-19  area / D^2, volume / D^3 (part and twins; Newell normals, no triangulation)
  20     log1p(triangles = sum of (face size - 2)) / 10
  21-27  prim type one-hot (box, wedge, cyl, cone, uvsphere, icosphere, torus)
  28-35  colour one-hot (8)
  36-38  part mirror flag, has array, has mirror op
  39     parent depth / 8
  40-47  op counts / 8 by kind (taper, loopcut, inset, extrude, bevel, array, mirror, xform)
  48     open-part flag (state.open_part_features), 49 the open part does not build yet
  50-63  zero (spare)
Plus two integers per part for the model's embeddings: order index and parent index (-1 = root).
"""
import numpy as np

from ..ir.ops import PRIM_TYPES

N_IN = 64
OP_KINDS = ("taper", "loopcut", "inset", "extrude", "bevel", "array", "mirror", "xform")
PALETTE = 8


def _base(name):
    return name.split(".mirror_")[0]


def _surface(mesh):
    """(area, signed volume, triangles) of a mesh without triangulating: per face the Newell normal N (|N| = twice
    the polygon's area); volume = sum p0 . N / 6 (the divergence theorem; equal to any fan from p0 on a planar face);
    triangles = sum (n - 2). Vectorised by face size (the per-face fan triangulation cost ~0.1 s per part)."""
    v, by = mesh.verts, {}
    for face in mesh.faces:
        by.setdefault(len(face), []).append(face)
    area = vol = 0.0
    tris = 0
    for n, faces in by.items():
        p = v[np.asarray(faces)]  # (m, n, 3)
        normal = np.cross(p, np.roll(p, -1, axis=1)).sum(1)
        area += float(np.linalg.norm(normal, axis=1).sum()) / 2
        vol += float(np.einsum("ij,ij->", p[:, 0], normal)) / 6
        tris += (n - 2) * len(faces)
    return area, vol, tris


def part_features(program, built, order=None, centre=None, d=None):
    """(features (P, N_IN) float64, order index (P,), parent index (P,)) for `program`'s parts in `order` (default:
    program order) from `built` = kernel.build(program, cfg). `centre`, `d`: the frame (default: `built`'s AABB centre
    and diagonal; the open part passes the origin and the program's D)."""
    names = order or [p.name for p in program.parts]
    index = {n: i for i, n in enumerate(names)}
    by = {p.name: p for p in program.parts}
    allv = np.concatenate([m.mesh.verts for m in built])
    lo, hi = allv.min(0), allv.max(0)
    centre = (lo + hi) / 2 if centre is None else np.asarray(centre, float)
    d = float(np.linalg.norm(hi - lo)) if d is None else float(d)
    groups = {}
    for m in built:
        groups.setdefault(_base(m.name), []).append(m)
    out = np.zeros((len(names), N_IN))
    parents = np.full(len(names), -1, dtype=np.int64)
    for i, name in enumerate(names):
        part, ms = by[name], groups[name]
        own = next(m for m in ms if m.name == name)
        v = np.concatenate([m.mesh.verts for m in ms])
        f = out[i]
        f[0:3], f[3:6] = (v.min(0) - centre) / d, (v.max(0) - centre) / d
        f[6:9] = (v.mean(0) - centre) / d
        r = own.frame[:3, :3]
        f[9:12], f[12:15] = r[:, 0], r[:, 1]
        inv = np.linalg.inv(own.frame)
        local = own.mesh.verts @ inv[:3, :3].T + inv[:3, 3]
        f[15:18] = (local.max(0) - local.min(0)) / d
        surf = [_surface(m.mesh) for m in ms]
        f[18] = sum(x[0] for x in surf) / d ** 2
        f[19] = sum(x[1] for x in surf) / d ** 3
        f[20] = np.log1p(sum(x[2] for x in surf)) / 10
        prim = part.ops[0].params["type"]
        f[21 + PRIM_TYPES.index(prim)] = 1.0
        if part.color < PALETTE:
            f[28 + part.color] = 1.0
        kinds = [op.kind for op in part.ops[1:]]
        f[36], f[37], f[38] = float(part.mirror != "none"), float("array" in kinds), float("mirror" in kinds)
        depth, p = 0, part
        while p.parent:
            depth, p = depth + 1, by[p.parent]
        f[39] = depth / 8
        for k in kinds:
            if k in OP_KINDS:
                f[40 + OP_KINDS.index(k)] += 1 / 8
        if part.parent:
            parents[i] = index[part.parent]
    return out, np.arange(len(names), dtype=np.int64), parents
