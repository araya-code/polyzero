"""Part features for the brain's part tokens (step-7 advisor review change 6; replaces the draft's PCA axes, which are
ambiguous in sign and order). Computed from the built program (data = what is built, R13). One function for
precompute and search; callers cache it by the part's D30 digest (PartMesh.key) where they have one.

Per program part (mirror copies `name.mirror_*` are folded into their part: union geometry + the mirror flag),
N_IN = 64 floats, every length / D (D = the program's built AABB diagonal), positions relative to the AABB centre:
   0-5   world AABB min, max of the part and its twins
   6-8   vertex centroid of the part and its twins
   9-14  world rotation of the part's own frame, 6D (first two columns)
  15-17  local AABB extents of the part (its own frame, exact), twins excluded
  18-19  area / D^2, volume / D^3 (part and twins)
  20     log1p(triangles) / 10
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


def _volume(mesh):
    v = mesh.verts
    return sum(float(np.dot(v[a], np.cross(v[b], v[c]))) for a, b, c in mesh.triangles()) / 6.0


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
        f[18] = sum(m.mesh.area(face) for m in ms for face in m.mesh.faces) / d ** 2
        f[19] = sum(_volume(m.mesh) for m in ms) / d ** 3
        f[20] = np.log1p(sum(len(m.mesh.triangles()) for m in ms)) / 10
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
