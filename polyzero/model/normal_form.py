"""Per-part normal form for the action codec (M2 plan, `actions_v1`).

strict:  prim -> details -> arrays -> mirror ops -> one pose xform            (the plan as written)
relaxed: prim -> one pre xform -> details -> arrays -> mirror ops -> one pose xform

Details are taper, loopcut, extrude, inset, bevel (their order is kept; so is the order of arrays). Every xform is
merged: a leading scale folds into prim.size (prims are their bounding box times size, so this is exact), the rest
compose into the pose (strict) or into pre (the xforms before the first array / mirror op) and pose (relaxed). The
composed frame a part hands its children is unchanged by construction (pre @ pose = the product of all xforms).

A rewrite is accepted only if the whole program builds to the same parts: same faces, vertices within
`TOL_M` (the IR keeps 4 decimals, so composed angles and offsets carry rounding noise), same child frames.
Otherwise the part has no normal form of that kind; the caller counts it (expressibility report).
"""
import numpy as np

from ..ir.schema import Op, Program, Part
from ..kernel import build
from ..kernel.ops import rotation

DETAILS = ("taper", "loopcut", "extrude", "inset", "bevel")
TOL_M = 1e-4  # a tenth of weld_distance_m


def euler(r):
    """XYZ Euler degrees of a rotation matrix, inverse of kernel.ops.rotation (R = Rz @ Ry @ Rx)."""
    sb = -r[2, 0]
    if abs(sb) < 1 - 1e-9:
        a, b, c = np.arctan2(r[2, 1], r[2, 2]), np.arcsin(sb), np.arctan2(r[1, 0], r[0, 0])
    else:  # gimbal: put the whole z-x angle into z
        a, b, c = 0.0, np.copysign(np.pi / 2, sb), np.arctan2(-r[0, 1], r[1, 1])
    return [float(np.degrees(v)) + 0.0 for v in (a, b, c)]


def _rigid(params):
    out = np.eye(4)
    out[:3, :3] = rotation(params.get("rotate", [0, 0, 0]))
    out[:3, 3] = params.get("translate", [0, 0, 0])
    return out


def _xform(m, digits=4):
    """An xform op for a 4x4 rigid transform, or None if it is the identity at IR precision."""
    t = [round(float(v), digits) + 0.0 for v in m[:3, 3]]
    r = [round(v, digits) + 0.0 for v in euler(m[:3, :3])]
    if not any(t) and not any(r):
        return None
    return Op("xform", {"translate": t, "rotate": r, "scale": [1.0, 1.0, 1.0]})


def rewrite(part, relaxed=False):
    """The part's ops in normal form (a list of Op), or None when it cannot be written that way at all
    (a non-leading scale: xform scale is not in the action space)."""
    ops = part.ops
    prim = dict(ops[0].params)
    rest = list(ops[1:])
    if rest and rest[0].kind == "xform" and rest[0].params.get("scale", [1, 1, 1]) != [1, 1, 1]:
        s = rest[0].params["scale"]
        prim["size"] = [round(a * b, 4) for a, b in zip(prim["size"], s)]
        rest[0] = Op("xform", dict(rest[0].params, scale=[1.0, 1.0, 1.0]))
    if any(op.kind == "xform" and op.params.get("scale", [1, 1, 1]) != [1, 1, 1] for op in rest):
        return None
    cut = next((i for i, op in enumerate(rest) if op.kind == "mirror" or op.kind == "array"), 0)  # no pre without one
    pre, pose = np.eye(4), np.eye(4)
    for i, op in enumerate(rest):
        if op.kind == "xform":
            if relaxed and i < cut:
                pre = _rigid(op.params) @ pre
            else:
                pose = _rigid(op.params) @ pose
    out = [Op("prim", prim)]
    if relaxed and (x := _xform(pre)) is not None:
        out.append(x)
    out += [op for op in rest if op.kind in DETAILS]
    out += [op for op in rest if op.kind == "array"]
    out += [op for op in rest if op.kind == "mirror"]
    if (x := _xform(pose)) is not None:
        out.append(x)
    return out


def _same(a, b):
    if len(a) != len(b):
        return False
    for p, q in zip(a, b):
        if p.name != q.name or p.mesh.faces != q.mesh.faces or p.mesh.verts.shape != q.mesh.verts.shape:
            return False
        if np.abs(p.mesh.verts - q.mesh.verts).max(initial=0) > TOL_M or np.abs(p.frame - q.frame).max() > TOL_M:
            return False
    return True


def program_with(program, name, ops):
    parts = [Part(p.name, ops if p.name == name else p.ops, p.parent, p.color, p.material_slot, p.mirror,
                  p.material) for p in program.parts]
    return Program(program.object, program.polyir_version, program.palette, program.budget, parts)


def normal_ops(program, part, cfg, ref=None, *, op_prefix=None):
    """(status, ops): the ONE spelling of a part (strict if it builds the same, else relaxed), as `check` rates it;
    ops is None when the part has none ('scale' or 'differs')."""
    ref = build(program, cfg, prefix=op_prefix) if ref is None else ref
    for relaxed in (False, True):
        ops = rewrite(part, relaxed)
        if ops is None:
            return "scale", None
        if [(o.kind, o.params) for o in ops] == [(o.kind, o.params) for o in part.ops]:
            return ("relaxed" if relaxed else "already"), ops
        try:
            same = _same(ref, build(program_with(program, part.name, ops), cfg, prefix=op_prefix))
        except Exception:  # noqa: BLE001  (a rewrite that no longer validates or builds is a failed rewrite)
            same = False
        if same:
            return ("relaxed" if relaxed else "strict"), ops
    return "differs", None


def check(program, cfg):
    """Per part: 'already' (already in normal form), 'strict', 'relaxed' (only the relaxed form builds the same),
    or the reason it has none ('scale', 'differs'). Each part is rewritten alone, the others kept."""
    ref = build(program, cfg)
    return {part.name: normal_ops(program, part, cfg, ref)[0] for part in program.parts}


def _content_hash(part):
    import hashlib
    import json
    body = {"ops": [[o.kind, o.params] for o in part.ops], "color": part.color, "mirror": part.mirror}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=float).encode()).hexdigest()


def part_order(program, cfg, *, built=None):
    """Emission order of the parts (actions_v1): topological; among the ready parts the largest posed-AABB
    diagonal first, quantised to 0.01 D (D = the whole model's AABB diagonal); ties to the lower z_min, then the
    content hash. Mirror copies are not parts (each part is emitted once, with its part_mirror flag)."""
    import heapq
    meshes = {p.name: p.mesh.verts for p in (build(program, cfg) if built is None else built)}
    allv = np.concatenate(list(meshes.values()))
    d = float(np.linalg.norm(allv.max(0) - allv.min(0))) or 1.0
    key = {}
    for part in program.parts:
        v = meshes[part.name]
        diag = float(np.linalg.norm(v.max(0) - v.min(0)))
        key[part.name] = (-round(diag / (0.01 * d)), round(float(v[:, 2].min()), 4), _content_hash(part))
    kids = {}
    for part in program.parts:
        kids.setdefault(part.parent, []).append(part.name)
    ready = [(key[n], n) for n in kids.get(None, [])]
    heapq.heapify(ready)
    out = []
    while ready:
        _, n = heapq.heappop(ready)
        out.append(n)
        for c in kids.get(n, []):
            heapq.heappush(ready, (key[c], c))
    return out
