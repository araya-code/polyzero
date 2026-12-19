"""actions_v1 codec DRAFT (M2 plan step 5; STOP C decides the numbers in default.yaml model.actions_v1).

A program in relaxed normal form (normal_form.py) becomes a flat list of tokens, parts in `part_order`:
  PART(parent ptr, colour, role, part_mirror)  PRIM(type, segments.., size bins)  [PRE(translate, rotate)]
  per detail op: OP(kind, categorical fields, number bins)   per array: ARRAY(..)   [MIRROR_OP(axis)]
  POSE(world translate bins, world rotate classes)            ... END
Every binned number carries its residual, so `decode(encode(p))` rebuilds p (to IR precision); `decode(...,
residuals=False)` drops them, which is what a policy without a residual head would emit (the quantisation error).
D = the program's built AABB diagonal (the "target scale" condition). Roles: "other" until the generators exist.
"""
import math

import numpy as np

from ..ir.schema import Op, Part, Program
from ..ir.validator import analyse
from ..kernel import build
from ..kernel.ops import rotation
from .normal_form import euler, normal_program, part_order

DEFAULTS = {
    "size_bins": 64, "size_range": [0.005, 1.0],        # log bins x D (prim size, linear-array offset magnitude)
    "translate_bins": 64, "translate_range": [-1.0, 1.0],  # linear bins x D, world (POSE) and local (PRE)
    "rotate_step_deg": 7.5,                              # 48 classes per axis
    "length_bins": 32, "length_range": [0.0005, 0.5],   # log bins x D: inset/bevel width, extrude distance, inset
    "unit_bins": 32,                                     # (0, 1]: loopcut position, taper factor / taper max
    "pose_frame": "world",                               # POSE in the world frame, or "parent": the part's own xform
}                                                        # in its parent's frame (step-7 bake-off, advisor Q1)
# residual groups (decode(..., residuals=...) may drop any subset; step-7 bake-off per-field attribution)
GROUPS = ("size", "pre_t", "pre_r", "pose_t", "pose_r", "offset", "length", "width", "unit")


def _keep(residuals):
    """residuals: True (keep all), False (drop all) or a collection of GROUPS to drop -> group -> bool."""
    if residuals is True or residuals is False:
        return lambda g: residuals
    bad = set(residuals) - set(GROUPS)
    if bad:
        raise ValueError(f"unknown residual groups {sorted(bad)}")
    return lambda g: g not in residuals


def _rigid(t, r):
    m = np.eye(4)
    m[:3, :3] = rotation(r)
    m[:3, 3] = t
    return m


class Q:
    """The quantisers: value -> (bin, residual) and back."""

    def __init__(self, d, c=None):
        self.d, self.c = d, {**DEFAULTS, **(c or {})}

    def log(self, v, bins, rng):
        lo, hi = math.log(rng[0] * self.d), math.log(rng[1] * self.d)
        step = (hi - lo) / (bins - 1)
        k = min(bins - 1, max(0, round((math.log(v) - lo) / step)))
        return k, math.log(v) - (lo + k * step)

    def unlog(self, k, res, bins, rng):
        lo, hi = math.log(rng[0] * self.d), math.log(rng[1] * self.d)
        return math.exp(lo + k * (hi - lo) / (bins - 1) + res)

    def lin(self, v, bins, rng):
        lo, hi = rng[0] * self.d, rng[1] * self.d
        step = (hi - lo) / (bins - 1)
        k = min(bins - 1, max(0, round((v - lo) / step)))
        return k, v - (lo + k * step)

    def unlin(self, k, res, bins, rng):
        lo, hi = rng[0] * self.d, rng[1] * self.d
        return lo + k * (hi - lo) / (bins - 1) + res

    def rot(self, a):
        s = self.c["rotate_step_deg"]
        k = round(a / s) % round(360 / s)
        res = (a - k * s + 180) % 360 - 180
        return k, res

    def unrot(self, k, res):
        return k * self.c["rotate_step_deg"] + res

    # vectors
    def vlog(self, v, key):
        return [self.log(x, self.c[f"{key}_bins"], self.c[f"{key}_range"]) for x in v]

    def vunlog(self, kr, key, residuals):
        return [self.unlog(k, r if residuals else 0.0, self.c[f"{key}_bins"], self.c[f"{key}_range"]) for k, r in kr]

    def vlin(self, v):
        return [self.lin(x, self.c["translate_bins"], self.c["translate_range"]) for x in v]

    def vunlin(self, kr, residuals):
        return [self.unlin(k, r if residuals else 0.0, self.c["translate_bins"], self.c["translate_range"])
                for k, r in kr]

    def signed_len(self, v):
        k, r = self.log(abs(v), self.c["length_bins"], self.c["length_range"])
        return {"sign": 1 if v >= 0 else -1, "bin": (k, r)}

    def unsigned_len(self, t, residuals):
        k, r = t["bin"]
        return t["sign"] * self.unlog(k, r if residuals else 0.0, self.c["length_bins"], self.c["length_range"])

    def width_len(self, t, residuals):
        """D52 O1 width fields (inset width, bevel width, extrude inset): residual clipped to the bin's range
        [-step/2, +step/2] (model.width_mask); otherwise as unsigned_len."""
        k, r = t["bin"]
        bins, rng = self.c["length_bins"], self.c["length_range"]
        half = (math.log(rng[1] * self.d) - math.log(rng[0] * self.d)) / (bins - 1) / 2
        r = min(max(r, -half), half) if residuals else 0.0
        return t["sign"] * self.unlog(k, r, bins, rng)

    def unit(self, v, top=1.0):
        n = self.c["unit_bins"]
        k = min(n - 1, max(0, round(v / top * n - 0.5)))
        return k, v - (k + 0.5) * top / n

    def ununit(self, kr, residuals, top=1.0):
        k, r = kr
        return (k + 0.5) * top / self.c["unit_bins"] + (r if residuals else 0.0)


def scale_of(program, cfg):
    v = np.concatenate([p.mesh.verts for p in build(program, cfg)])
    return float(np.linalg.norm(v.max(0) - v.min(0)))


def encode(program, cfg, c=None, d=None, order=None, *, op_prefix=None, roles=None):
    """Tokens of a program, or raise ValueError when a part has no relaxed normal form. d / order (value labels: a
    perturbed program quantised like its expert) override the scale D and the part order; None = the program's own.
    op_prefix optionally reuses NumPy op states with transforms applied in reference order.
    roles maps original part names to roles; unnamed roles default to "other"."""
    errors, program = analyse(program, cfg)
    if errors:
        raise ValueError("; ".join(errors))
    ref = build(program, cfg, prefix=op_prefix)
    v = np.concatenate([p.mesh.verts for p in ref])
    q = Q(float(np.linalg.norm(v.max(0) - v.min(0))) if d is None else d, c)
    taper_max = cfg["limits"]["taper_factor_max"]
    by_name = {p.name: p for p in program.parts}
    normal = normal_program(program, cfg, ref, op_prefix=op_prefix)
    if order is None:
        order = part_order(program, cfg, built=ref if op_prefix is not None else None)
    else:
        order = list(order)
    index = {n: i for i, n in enumerate(order)}
    frames = {}
    tokens = [{"t": "BEGIN", "D": q.d, "palette": list(program.palette), "budget": program.budget}]
    roles = {} if roles is None else roles
    for name in order:
        part = by_name[name]
        _, ops = normal[name]
        tokens.append({"t": "PART", "parent": index[part.parent] if part.parent else None, "colour": part.color,
                       "role": roles.get(name, "other"), "mirror": part.mirror})
        prim = ops[0].params
        raw = {k: v for k, v in prim.items() if k not in ("type", "size")}
        if "thickness" in raw:  # torus thickness, a raw number: unit bins over its limits + residual (review Q1)
            raw["thickness"] = q.unit(raw["thickness"], cfg["limits"]["torus_thickness"][1])
        tokens.append({"t": "PRIM", "type": prim["type"], **raw, "size": q.vlog(prim["size"], "size")})
        rest = ops[1:]
        pre = np.eye(4)
        if rest and rest[0].kind == "xform" and any(o.kind in ("array", "mirror") for o in rest[1:]):
            p = rest[0].params
            pre = _rigid(p["translate"], p["rotate"])
            tokens.append({"t": "PRE", "translate": q.vlin(p["translate"]), "rotate": [q.rot(a) for a in p["rotate"]]})
            rest = rest[1:]
        pose = np.eye(4)
        if rest and rest[-1].kind == "xform":
            p = rest[-1].params
            pose = _rigid(p["translate"], p["rotate"])
            rest = rest[:-1]
        for op in rest:
            p = op.params
            if op.kind == "taper":
                tokens.append({"t": "OP", "kind": "taper", "axis": p["axis"], "factor": q.unit(p["factor"], taper_max)})
            elif op.kind == "loopcut":
                tokens.append({"t": "OP", "kind": "loopcut", "axis": p["axis"], "position": q.unit(p["position"])})
            elif op.kind == "inset":
                tokens.append({"t": "OP", "kind": "inset", "faces": p["faces"], "width": q.signed_len(p["width"])})
            elif op.kind == "extrude":
                tokens.append({"t": "OP", "kind": "extrude", "faces": p["faces"], "mode": p["mode"],
                               "distance": q.signed_len(p["distance"]),
                               "inset": q.signed_len(p["inset"]) if p["inset"] > 0 else None})
            elif op.kind == "bevel":
                tokens.append({"t": "OP", "kind": "bevel", "edges": p["edges"], "segments": p["segments"],
                               "width": q.signed_len(p["width"])})
            elif op.kind == "array":
                if p["mode"] == "radial":
                    tokens.append({"t": "ARRAY", "mode": "radial", "count": p["count"], "axis": p["axis"],
                                   "angle": p["angle"]})
                else:
                    tokens.append({"t": "ARRAY", "mode": "linear", "count": p["count"], "offset": q.vlin(p["offset"])})
            elif op.kind == "mirror":
                tokens.append({"t": "MIRROR_OP", "axis": p["axis"]})
            else:
                raise ValueError(f"{name}: unexpected {op.kind} in normal form")
        outer = frames[part.parent] if part.parent else np.eye(4)
        world = outer @ pose
        frames[name] = world @ pre
        rel = pose if q.c["pose_frame"] == "parent" else world
        tokens.append({"t": "POSE", "translate": q.vlin(rel[:3, 3]),
                       "rotate": [q.rot(a) for a in euler(rel[:3, :3])]})
    tokens.append({"t": "END"})
    return tokens


def _xop(t, r):
    t = [round(float(v), 4) + 0.0 for v in t]
    r = [round(float(v), 4) + 0.0 for v in r]
    return Op("xform", {"translate": t, "rotate": r, "scale": [1.0, 1.0, 1.0]}) if any(t) or any(r) else None


def decode(tokens, cfg, residuals=True, c=None):
    """Program of tokens. residuals: True, False, or the GROUPS whose residuals are dropped."""
    head = tokens[0]
    q = Q(head["D"], c)
    keep = _keep(residuals)
    taper_max = cfg["limits"]["taper_factor_max"]
    parts, frames, names = [], [], []
    i = 1
    while tokens[i]["t"] != "END":
        pt = tokens[i]
        prim = tokens[i + 1]
        i += 2
        p = {k: v for k, v in prim.items() if k not in ("t", "size")}
        p["size"] = [round(v, 4) for v in q.vunlog(prim["size"], "size", keep("size"))]
        if "thickness" in p:
            p["thickness"] = round(q.ununit(p["thickness"], keep("unit"), cfg["limits"]["torus_thickness"][1]), 4)
        ops = [Op("prim", p)]
        pre = np.eye(4)
        if tokens[i]["t"] == "PRE":
            t = q.vunlin(tokens[i]["translate"], keep("pre_t"))
            r = [q.unrot(k, res if keep("pre_r") else 0.0) for k, res in tokens[i]["rotate"]]
            if (x := _xop(t, r)) is not None:
                ops.append(x)
                pre = _rigid(x.params["translate"], x.params["rotate"])
            i += 1
        while tokens[i]["t"] in ("OP", "ARRAY", "MIRROR_OP"):
            t = tokens[i]
            if t["t"] == "MIRROR_OP":
                ops.append(Op("mirror", {"axis": t["axis"]}))
            elif t["t"] == "ARRAY":
                if t["mode"] == "radial":
                    ops.append(Op("array", {k: t[k] for k in ("mode", "count", "axis", "angle")}))
                else:
                    off = [round(v, 4) for v in q.vunlin(t["offset"], keep("offset"))]
                    ops.append(Op("array", {"mode": "linear", "count": t["count"], "offset": off}))
            elif t["kind"] == "taper":
                ops.append(Op("taper", {"axis": t["axis"], "factor": round(q.ununit(t["factor"], keep("unit"), taper_max), 4)}))
            elif t["kind"] == "loopcut":
                ops.append(Op("loopcut", {"axis": t["axis"], "position": round(q.ununit(t["position"], keep("unit")), 4)}))
            elif t["kind"] == "inset":
                ops.append(Op("inset", {"faces": t["faces"], "width": round(q.width_len(t["width"], keep("width")), 4)}))
            elif t["kind"] == "extrude":
                ops.append(Op("extrude", {"faces": t["faces"], "mode": t["mode"],
                                          "distance": round(q.unsigned_len(t["distance"], keep("length")), 4),
                                          "inset": round(q.width_len(t["inset"], keep("width")), 4) if t["inset"] else 0.0}))
            elif t["kind"] == "bevel":
                ops.append(Op("bevel", {"edges": t["edges"], "segments": t["segments"],
                                        "width": round(q.width_len(t["width"], keep("width")), 4)}))
            i += 1
        pose_t = tokens[i]
        assert pose_t["t"] == "POSE"
        i += 1
        pt_t = q.vunlin(pose_t["translate"], keep("pose_t"))
        pt_r = [q.unrot(k, res if keep("pose_r") else 0.0) for k, res in pose_t["rotate"]]
        outer = frames[pt["parent"]] if pt["parent"] is not None else np.eye(4)
        if q.c["pose_frame"] == "parent":
            x = _xop(pt_t, pt_r)
            local = np.eye(4)
        else:
            world = _rigid(pt_t, pt_r)
            local = np.linalg.inv(outer) @ world
            x = _xop(local[:3, 3], euler(local[:3, :3]))
        if x is not None:
            ops.append(x)
            local = _rigid(x.params["translate"], x.params["rotate"])
        frames.append(outer @ local @ pre)
        name = f"p{len(names)}"
        names.append(name)
        parts.append(Part(name, ops, names[pt["parent"]] if pt["parent"] is not None else None, pt["colour"], 0,
                          pt["mirror"]))
    return Program("decoded", 1, head["palette"], head["budget"], parts)
