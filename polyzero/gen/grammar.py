"""Procedural generator grammar (M2 step 4): blueprints of parts -> PolyIR programs.

A Blueprint is a list of PartSpecs, parents first. Each part has a role, a parent and an attachment rule (the
`attach` label: which face or edge of the parent it is snapped to). Kinds place parts with the snap helpers below,
so contact holds by construction; `emit` then checks it on the built mesh (contact assert: every non-root part's
surface touches its parent's within the weld distance, the Judge's own touch test) and the flush assert (no two
parts have faces in one plane facing the same way with shared area: contact is stacked, i.e. opposite normals, or a
real sink/overlap whose sunk faces are buried; never flush tops or duplicate surfaces).

Emission is the relaxed normal form (polyzero/model/normal_form.py):
    prim -> [pre xform] -> details (taper, loopcut, extrude, inset, bevel) -> arrays -> mirror ops -> [pose xform]
A pre xform is only written when an array or a mirror op follows (otherwise it would not be a pre xform).
Poses are given either in the parent's frame (`local`) or in the world (`world`, converted at emit time against
the parent's ROUNDED frame, so rounding never accumulates down the tree).

Determinism: no set iteration anywhere in polyzero/gen; randomness only from the numpy Generator a kind gets.
"""
from dataclasses import dataclass, field

import numpy as np

from ..config import load_config
from ..ir.schema import Op, Part, Program
from ..judge.checks import _touch
from ..kernel import build
from ..kernel.build import BuildCache
from ..kernel.ops import rotation
from ..model.normal_form import euler

DETAIL_KINDS = ("taper", "loopcut", "extrude", "inset", "bevel")
PRESETS = ("plain", "varied", "hard")
DECIMALS = 4

_CFG = None


def config():
    global _CFG
    if _CFG is None:
        _CFG = load_config()
    return _CFG


class GenError(AssertionError):
    """A generator broke one of its own guarantees (contact, palette, part cap, normal form)."""


# ---------------------------------------------------------------- transforms

def rigid(translate=(0.0, 0.0, 0.0), rotate=(0.0, 0.0, 0.0)):
    """4x4 rigid transform: rotate (XYZ Euler degrees, kernel convention) then translate."""
    m = np.eye(4)
    m[:3, :3] = rotation(list(rotate))
    m[:3, 3] = translate
    return m


def T(x=0.0, y=0.0, z=0.0):
    return rigid((x, y, z))


def R(x=0.0, y=0.0, z=0.0):
    return rigid((0.0, 0.0, 0.0), (x, y, z))


def r4(v):
    return round(float(v), DECIMALS) + 0.0


def xform_params(m):
    """(params, rounded matrix) of an xform op for a rigid 4x4, or (None, identity) at IR precision."""
    t = [r4(v) for v in m[:3, 3]]
    r = [r4(a) for a in euler(m[:3, :3])]
    if not any(t) and not any(r):
        return None, np.eye(4)
    return {"translate": t, "rotate": r, "scale": [1.0, 1.0, 1.0]}, rigid(t, r)


def snap(value, step=0.01, low=None):
    """Grid snap (house style: 0.01 m); `low` keeps it from snapping to zero."""
    out = round(round(float(value) / step) * step, 6)
    if low is not None:
        out = max(out, low)
    return out + 0.0


def snap_angle(deg, step=7.5):
    return round(float(deg) / step) * step + 0.0


# ---------------------------------------------------------------- attachment rules (snap helpers)
# A "box" is (low xyz, high xyz) of a part's prim in its own space (prim origin: bottom centre).

def prim_box(size):
    sx, sy, sz = size
    return np.array([-sx / 2, -sy / 2, 0.0]), np.array([sx / 2, sy / 2, sz])


def on_top(parent_top_z, x=0.0, y=0.0, sink=0.0):
    """Child prim (origin bottom centre) standing on the parent's top face (face contact; `sink` embeds it)."""
    return T(x, y, parent_top_z - sink)


def under(parent_bottom_z, child_height, x=0.0, y=0.0, sink=0.0):
    """Child hanging below the parent's bottom face, its top face on it."""
    return T(x, y, parent_bottom_z - child_height + sink)


def hinge(edge_point, axis_deg, child_edge_local):
    """Pose that rotates a child about a hinge line and keeps the child's local point `child_edge_local` on the
    parent's edge point (edge contact). axis_deg = (rx, ry, rz) Euler degrees."""
    rot = R(*axis_deg)
    p = rot[:3, :3] @ np.asarray(child_edge_local, float)
    return T(*(np.asarray(edge_point, float) - p)) @ rot


def against_face(face_coord, axis, sign, thickness, sink=0.0):
    """Offset along `axis` that puts a slab of `thickness` on the outside of a parent face at `face_coord`
    (normal = sign * axis), sunk `sink` into it. Returns the slab's low coordinate along the axis."""
    if sign > 0:
        return face_coord - sink
    return face_coord - thickness + sink


def apothem(radius, segments):
    """Distance from a cyl/cone axis to the middle of a side face (kernel prims: vertices on the radius)."""
    return radius * float(np.cos(np.pi / segments))


# ---------------------------------------------------------------- palettes

def hex_colour(rgb):
    rgb = np.clip(np.round(np.asarray(rgb, float) * 255), 0, 255).astype(int)
    return "#" + "".join(f"{int(c):02X}" for c in rgb)


def parse_hex(h):
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5)])


def jitter_colour(rng, h, amount):
    """Flat colour with a small brightness/tint jitter (amount 0 = unchanged)."""
    if amount <= 0:
        return h.upper()
    c = parse_hex(h)
    c = c * (1.0 + rng.uniform(-amount, amount)) + rng.uniform(-amount / 3, amount / 3, 3)
    return hex_colour(np.clip(c, 0.02, 0.98))


# ---------------------------------------------------------------- parameter draws

def draw(rng, preset, canon, lo, hi, jitter=0.06):
    """plain: canonical value +- jitter (relative, clipped to the range); varied / hard: uniform over the range."""
    if preset == "plain":
        v = canon * (1.0 + rng.uniform(-jitter, jitter))
    else:
        v = rng.uniform(lo, hi)
    return float(min(max(v, lo), hi))


def draw_int(rng, preset, canon, lo, hi):
    if preset == "plain":
        return int(canon)
    return int(rng.integers(lo, hi + 1))


def chance(rng, p):
    return bool(rng.random() < p)


# ---------------------------------------------------------------- blueprint

@dataclass
class PartSpec:
    name: str
    role: str
    parent: str | None
    colour: str                       # palette key (Blueprint.colours)
    prim: dict                        # type, size, segments, ...
    attach: str = "root"              # attachment rule (documentation + coverage)
    pre: np.ndarray | None = None     # only with arrays / mirror ops
    details: list = field(default_factory=list)   # [(kind, params)]
    arrays: list = field(default_factory=list)    # [params]
    mirror_ops: list = field(default_factory=list)  # ["x" | "y"]
    local: np.ndarray | None = None   # pose in the parent's frame
    world: np.ndarray | None = None   # or pose in the world (converted at emit)
    part_mirror: str = "none"


class Blueprint:
    def __init__(self, kind, budget, colours):
        """colours: {key: "#RRGGBB"}; the palette keeps only the used ones, in first-use order."""
        self.kind, self.budget, self.colours = kind, budget, dict(colours)
        self.parts = []
        self._by_name = {}

    def add(self, spec):
        if spec.name in self._by_name:
            raise GenError(f"duplicate part {spec.name}")
        if spec.parent is not None and spec.parent not in self._by_name:
            raise GenError(f"{spec.name}: parent {spec.parent} must come first")
        if spec.pre is not None and not (spec.arrays or spec.mirror_ops):
            raise GenError(f"{spec.name}: a pre xform needs an array or a mirror op after it")
        if spec.local is not None and spec.world is not None:
            raise GenError(f"{spec.name}: give local or world, not both")
        if spec.colour not in self.colours:
            raise GenError(f"{spec.name}: unknown colour {spec.colour}")
        self.parts.append(spec)
        self._by_name[spec.name] = spec
        return spec

    def get(self, name):
        return self._by_name[name]

    def depth(self, name):
        d, p = 0, self._by_name[name]
        while p.parent is not None:
            d += 1
            p = self._by_name[p.parent]
        return d

    # -- emission

    def _poses(self):
        """{name: (pre params, pose params)} with rounded matrices; world poses resolved against rounded frames."""
        frames, out = {}, {}
        for s in self.parts:
            outer = frames[s.parent] if s.parent else np.eye(4)
            pre_p, pre_m = (None, np.eye(4)) if s.pre is None else xform_params(s.pre)
            if s.world is not None:
                local = np.linalg.inv(outer) @ s.world
            elif s.local is not None:
                local = s.local
            else:
                local = np.eye(4)
            pose_p, pose_m = xform_params(local)
            frames[s.name] = outer @ pose_m @ pre_m
            out[s.name] = (pre_p, pose_p)
        return out

    def program(self, cfg=None, poses=None, ground_shift=0.0):
        cfg = cfg or config()
        poses = poses or self._poses()
        palette, index = [], {}
        parts = []
        for s in self.parts:
            hexc = self.colours[s.colour].upper()
            if hexc not in index:
                index[hexc] = len(palette)
                palette.append(hexc)
            prim = {k: (([r4(x) for x in v]) if k == "size" else v) for k, v in s.prim.items()}
            ops = [Op("prim", prim)]
            pre_p, pose_p = poses[s.name]
            if pre_p is not None:
                ops.append(Op("xform", pre_p))
            for kind, params in s.details:
                if kind not in DETAIL_KINDS:
                    raise GenError(f"{s.name}: {kind} is not a detail op")
                ops.append(Op(kind, {k: (r4(v) if isinstance(v, float) else v) for k, v in params.items()}))
            for a in s.arrays:
                a = dict(a)
                if a["mode"] == "linear":
                    a["offset"] = [r4(v) for v in a["offset"]]
                ops.append(Op("array", a))
            for axis in s.mirror_ops:
                ops.append(Op("mirror", {"axis": axis}))
            if s.parent is None and ground_shift:
                m = rigid(pose_p["translate"], pose_p["rotate"]) if pose_p else np.eye(4)
                pose_p, _ = xform_params(T(0, 0, ground_shift) @ m)
            if pose_p is not None:
                ops.append(Op("xform", pose_p))
            parts.append(Part(s.name, ops, s.parent, index[hexc], 0, s.part_mirror, ""))
        if not 3 <= len(palette) <= 6:
            raise GenError(f"palette has {len(palette)} colours, want 3-6")
        return Program(self.kind, cfg["polyir_version"], palette, self.budget, parts)

    def emit(self, cfg=None, cache=None):
        """-> (Program, built parts). Ground snap (lowest point to z = 0 by moving the root), contact + flush asserts.
        cache: a kernel BuildCache (pre-pose meshes; the ground snap only moves the root, so its rebuild is cheap).
        The returned meshes serve the asserts and the triangle count; the Program is the product."""
        cfg = cfg or config()
        cache = cache if cache is not None else BuildCache(cfg)
        poses = self._poses()
        prog = self.program(cfg, poses)
        built = build(prog, cfg, cache)
        low = min(float(p.mesh.verts[:, 2].min()) for p in built)
        if abs(low) > 1e-4:
            prog = self.program(cfg, poses, ground_shift=-low)
            built = build(prog, cfg, cache)
        roots = [s.name for s in self.parts if s.parent is None]
        if len(roots) != 1:
            raise GenError(f"want one root, got {roots}")
        contact_assert(built, cfg)
        flush_assert(built, cfg)
        tier = cfg["budget_tiers"][self.budget]
        if len(built) > tier["max_parts"]:
            raise GenError(f"{len(built)} parts > {tier['max_parts']} ({self.budget})")
        return prog, built

    def roles(self):
        return {s.name: s.role for s in self.parts}


def soup(mesh):
    index = np.array([(f[0], f[k], f[k + 1]) for f in mesh.faces for k in range(1, len(f) - 1)])
    return mesh.verts[index]


def contact_assert(built, cfg):
    """Every non-root built part (mirror copies included) touches its parent within the weld distance."""
    weld = cfg["weld_distance_m"]
    by_name = {p.name: p for p in built}
    for p in built:
        if p.parent is None:
            continue
        parent = by_name[p.parent]
        if not _touch(soup(p.mesh), soup(parent.mesh), weld):
            raise GenError(f"contact: {p.name} does not touch its parent {p.parent}")


def _clip(poly, a, b):
    """Sutherland-Hodgman: keep the part of a 2-D polygon left of the directed line a -> b."""
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        sp = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        sq = (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0])
        if sp >= 0:
            out.append(p)
        if (sp >= 0) != (sq >= 0):
            t = sp / (sp - sq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def _area(poly):
    if len(poly) < 3:
        return 0.0
    return 0.5 * abs(sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
                         for i in range(len(poly))))


def _overlap_area(t1, t2, normal):
    """Area shared by two coplanar triangles (3x3 world corners), measured in their common plane."""
    u = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)

    def flat(t):
        pts = [(float(p @ u), float(p @ v)) for p in t]
        a = (pts[1][0] - pts[0][0]) * (pts[2][1] - pts[0][1]) - (pts[1][1] - pts[0][1]) * (pts[2][0] - pts[0][0])
        return pts if a > 0 else pts[::-1]

    poly, clip = flat(t1), flat(t2)
    for i in range(3):
        poly = _clip(poly, clip[i], clip[(i + 1) % 3])
        if not poly:
            return 0.0
    return _area(poly)


def flush_faces(built, cfg, min_area=None):
    """Cross-part face pairs that lie in one plane, face the SAME way and share area (flush or duplicate
    surfaces). Stacked contact (opposite normals) and buried sinks are fine. -> [(part a, part b, area)]."""
    weld = cfg["weld_distance_m"]
    min_area = (2 * weld) ** 2 if min_area is None else min_area
    data = []
    for p in built:
        tri = soup(p.mesh)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        length = np.linalg.norm(n, axis=1)
        keep = length > 1e-12
        tri, n = tri[keep], n[keep] / length[keep][:, None]
        data.append((p.name, tri, n, np.einsum("ij,ij->i", n, tri[:, 0]), tri.min(axis=1), tri.max(axis=1)))
    out = []
    for i in range(len(data)):
        name_a, ta, na, da, lo_a, hi_a = data[i]
        for j in range(i + 1, len(data)):
            name_b, tb, nb, db, lo_b, hi_b = data[j]
            if (lo_a.min(0) > hi_b.max(0) + weld).any() or (lo_b.min(0) > hi_a.max(0) + weld).any():
                continue
            same = (na @ nb.T > 1 - 1e-6) & (np.abs(da[:, None] - db[None, :]) <= weld)
            if not same.any():
                continue
            same &= ((lo_a[:, None] <= hi_b[None] + weld) & (lo_b[None] <= hi_a[:, None] + weld)).all(axis=2)
            total = 0.0
            for a, b in zip(*np.nonzero(same)):
                total += _overlap_area(ta[a], tb[b], na[a])
            if total > min_area:
                out.append((name_a, name_b, total))
    return out


def flush_assert(built, cfg):
    """No two parts may have coincident or flush-coplanar faces (same plane, same facing, shared area)."""
    bad = flush_faces(built, cfg)
    if bad:
        a, b, area = bad[0]
        raise GenError(f"flush faces: {a} / {b} share {area:.2e} m2 of one plane ({len(bad)} pairs)")


def tris_of(built):
    return int(sum(len(f) - 2 for p in built for f in p.mesh.faces))


def fit_budget(make, budget, levels, start, cfg=None):
    """Level of detail search: make(level) -> Blueprint. Walk levels from `start` until the triangle count is
    inside the tier's range; return (Program, built, blueprint, level). If no level lands inside, the closest
    level that stays under the cap is returned (the Judge's tri gate is the cap; the floor is a generator aim)."""
    cfg = cfg or config()
    lo, hi = cfg["budget_tiers"][budget]["tris"]
    tried, best = {}, None
    cache = BuildCache(cfg)
    level = start
    for _ in range(len(levels) + 1):
        bp = make(levels[level])
        prog, built = bp.emit(cfg, cache)
        n = tris_of(built)
        tried[level] = n
        if lo <= n <= hi:
            return prog, built, bp, level
        if n <= hi and (best is None or n > best[0]):
            best = (n, prog, built, bp, level)
        step = 1 if n < lo else -1
        nxt = level + step
        if nxt < 0 or nxt >= len(levels) or nxt in tried:
            break
        level = nxt
    if best is None:
        raise GenError(f"no level of detail fits under {hi} tris ({budget}): {tried}")
    return best[1], best[2], best[3], best[4]


def feature_floor(diagonal, cfg=None):
    """Smallest safe detail length for a model of this diagonal: 3x the Judge's sliver feature size."""
    cfg = cfg or config()
    return 3.0 * max(2 * cfg["weld_distance_m"], cfg["sliver_min_feature_rel"] * diagonal)
