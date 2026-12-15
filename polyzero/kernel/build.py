"""Run a program: one world-space mesh per part, with the part's rigid frame (pivot).

`build(program, cfg, cache)` with a BuildCache is the M1.5 search path: each part's mesh is cached
BEFORE its pose (the translate of its last xform, and that xform's rotate when it is the last op),
so moving a part only re-places a cached mesh. Final results are always rebuilt without a cache.
"""
import marshal
from collections import OrderedDict
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from ..ir.schema import IRError, Op
from ..ir.validator import _plain, analyse
from . import ops, prims, selectors
from .mesh import KernelError, Mesh


@dataclass
class PartMesh:
    name: str
    parent: str | None
    color: int
    mesh: Mesh         # world space
    frame: np.ndarray  # 4x4 rigid transform: the part's pivot
    key: bytes | None = None          # cached build only: digest of the pre-pose mesh (+ mirror axes)
    place: np.ndarray | None = None   # cached build only: isometry, mesh = place @ pre-pose mesh


class _PrefixLRU:
    """Op-prefix states for _local (D50 leaf round): the mesh + rigid after ops[:i+1] (or the KernelError at op i),
    keyed by the exact (kind, params) prefix. Capped LRU (D29 memory rule); counts ops reused vs replayed."""

    def __init__(self, limit):
        self.limit, self.items = limit, OrderedDict()
        self.reused = self.replayed = 0

    def get(self, key):
        hit = self.items.get(key)
        if hit is not None:
            self.items.move_to_end(key)
        return hit

    def put(self, key, value):
        self.items[key] = value
        self.items.move_to_end(key)
        if len(self.items) > self.limit:
            self.items.popitem(last=False)


class BuildCache:
    """Pre-pose part meshes (or the KernelError they raise), keyed by part name + ops with the pose
    taken out. Use one cache per cfg: cfg values are not part of the key. prefix=True also keeps
    op-prefix states, so a part whose ops extend a built prefix replays only the new ops (opt-in; the
    meshes are byte-identical to prefix=False, tests/test_build_prefix.py)."""

    def __init__(self, cfg, prefix=False, native=False):
        self.limit = cfg["build_cache_limit"]
        self.items = {}
        self.norm, self.frozen, self.partkey = {}, {}, {}  # D52 O2: analyse's per-part memo; _frozen(params)
        # by params object; _part_key by part.ops object (search speed only: same keys, same meshes)
        self.placed, self.layout = {}, {}  # D52 O2 run 2: K1 moved meshes of unchanged parts; K3 part order
        self.prefix = _PrefixLRU(cfg["build_prefix_limit"]) if prefix else None
        # D52 O2: a native cache builds every op with a kernel arm (same bytes and errors, or a counted numpy
        # fallback): native="scalar" the pure-Python control arm (kernel.scalar_arm, the STOP C search kernel),
        # native=True / "rust" the Rust arm (polyzero.native). The arm is bound to this cache object (the cache key
        # does not carry it: one cache, one path). Search only: reference builders refuse it (require_python).
        self.native = None
        if native == "scalar":
            from . import scalar_arm
            self.native = scalar_arm.Arm(cfg)
        elif native is True or native == "rust":
            from .. import native as _native
            self.native = _native.Arm(cfg)
        elif native not in (False, None, "off"):
            raise ValueError(f"BuildCache native: {native!r} (False, 'scalar' or 'rust')")

    def get(self, key):
        return self.items.get(key)

    def put(self, key, value):
        if len(self.items) >= self.limit:
            self.items.clear()
        self.items[key] = value


_EYE4 = np.eye(4)  # copied, never written: np.eye is slow for tiny matrices

_TOO_WIDE = {"inset_too_wide", "bevel_too_wide"}

# Observe-only hook (D52 O1: the data normal form and the clamp/no-op counts). None in every normal build; when set
# (kernel.width_nf.trace), _local reports each op before it runs, _clamped each D22 clamp (the width asked and the
# width used, or None) and apply each D22(a) empty-selection no-op. It never changes what is built.
_observer = None


_REFERENCE = [False]  # set by reference_only(): this process builds references; a native arm raises (D52 9(i))


def reference_only():
    """Reference builders (ref_build, m1_gate, lifted_build) call this first: from then on every build in this
    process refuses a native arm (require_python). The NF trace refuses one by itself (its observer is set)."""
    _REFERENCE[0] = True


def require_python(cache=None, native=None):
    """Raise if a native arm reaches a reference build (D52 9(i)): the judge, dataset, NF/trace, ref_build, m1_gate
    and lifted_build never build with it."""
    if native is not None or getattr(cache, "native", None) is not None:
        raise RuntimeError("a reference build must use the Python kernel path, not a native arm (D52 9(i))")


def _native_step(native, mesh, op, cfg):
    """build._local's step through the native arm: the same mesh or KernelError as the Python step below."""
    got = native.apply(mesh, op) if op.kind != "prim" else None
    if got is not None:
        out, noop = got
        if noop and _observer is not None:
            _observer.noop()
        return out
    raw = prims.make(op.params) if op.kind == "prim" else apply(mesh, op, cfg)
    out = native.finalize(raw, source=mesh if op.kind == "xform" else None)
    if out is None:
        out = raw.finalize(cfg["planar_tol_m"])
        if out.has_coincident_faces(cfg["weld_distance_m"]):
            raise KernelError("coincident_faces")
    return out


def _clamped(run, width, cfg, mesh):
    """run(width) -> result. If width is too wide, use factor x the widest that builds (D22).

    Returns None (the op becomes a no-op) when the clamped width is below the floor or fails.
    The floor is the larger of min_m, the D21 sliver feature size and twice the weld distance.
    """
    try:
        return run(width)
    except KernelError as e:
        if e.code not in _TOO_WIDE:
            raise
    c = cfg["width_clamp"]
    low, high = 0.0, width  # low builds (zero is a no-op), high does not
    for _ in range(c["steps"]):
        mid = (low + high) / 2
        try:
            run(mid)
            low = mid
        except KernelError:  # any failure at a width the program never asked for means "too wide"
            high = mid
    diagonal = float(np.linalg.norm(mesh.verts.max(axis=0) - mesh.verts.min(axis=0)))
    floor = max(c["min_m"], cfg["sliver_min_feature_rel"] * diagonal, 2 * cfg["weld_distance_m"])
    use = low * c["factor"]
    if use < floor:
        out = None
    else:
        try:
            out = run(use)
        except KernelError:
            out = None
    if _observer is not None:
        _observer.clamp(width, None if out is None else use)
    return out


def apply(mesh, op, cfg):
    """Run one op. Empty selections and too-wide insets/bevels are repaired, not errors (D22)."""
    try:
        return _apply(mesh, op, cfg)
    except KernelError as e:
        if e.code == "empty_selection" and op.kind in ("inset", "extrude", "bevel"):
            if _observer is not None:
                _observer.noop()
            return mesh
        raise


def _apply(mesh, op, cfg):
    p = op.params
    if op.kind == "xform":
        return ops.xform(mesh, p)
    if op.kind == "taper":
        return ops.taper(mesh, p["axis"], p["factor"])
    if op.kind == "loopcut":
        return ops.loopcut(mesh, p["axis"], p["position"], cfg)
    if op.kind == "inset":
        chosen = selectors.faces(mesh, p["faces"], cfg)
        prep = ops.inset_prep(mesh, chosen)  # width-independent: shared by every width the D22 clamp tries
        out = _clamped(lambda w: ops.inset(mesh, chosen, w, prep)[0], p["width"], cfg, mesh)
        return mesh if out is None else out
    if op.kind == "extrude":
        chosen = selectors.faces(mesh, p["faces"], cfg)
        if p["inset"] > 0:
            prep = ops.inset_prep(mesh, chosen)
            both = _clamped(lambda w: ops.inset(mesh, chosen, w, prep), p["inset"], cfg, mesh)
            if both is not None:
                mesh, chosen = both
        return ops.extrude(mesh, chosen, p["distance"], p["mode"], cfg)
    if op.kind == "bevel":
        chosen = selectors.edges(mesh, p["edges"], cfg)
        prep = ops.bevel_prep(mesh, chosen)  # width-independent: shared by every width the D22 clamp tries
        out = _clamped(lambda w: ops.bevel(mesh, chosen, w, p["segments"], cfg, prep), p["width"], cfg, mesh)
        return mesh if out is None else out
    if op.kind == "mirror":
        return ops.mirror(mesh, p["axis"], cfg)
    return ops.array(mesh, p)


def _rigid(p):
    """The translate and rotate of an xform op; scale is not inherited."""
    out = _EYE4.copy()
    out[:3, :3] = ops.rotation(p["rotate"])
    out[:3, 3] = p["translate"]
    return out


def _local(part, cfg, ops=None, prefix=None, native=None):
    """The part's mesh in its parent's frame, and the rigid transform its xforms add. With a _PrefixLRU, resume
    from the longest cached op prefix (same states, so the same bytes) and cache every new state."""
    seq = part.ops if ops is None else ops
    rigid = _EYE4.copy()
    mesh = None
    start, keys = 0, []
    if prefix is not None:
        k = ()
        for op in seq:
            k = (k, op.kind, _frozen(op.params))
            keys.append(k)
        for j in range(len(seq), 0, -1):
            hit = prefix.get(keys[j - 1])
            if hit is None:
                continue
            if isinstance(hit[0], str):  # the prefix ends in a kernel error at op hit[2]
                prefix.reused += j
                error = KernelError(hit[0], hit[1])
                error.part, error.op_index = part.name, hit[2]
                raise error
            mesh, rigid = hit
            start = j
            break
        prefix.reused += start
        prefix.replayed += len(seq) - start
    for index in range(start, len(seq)):
        op = seq[index]
        if _observer is not None:
            _observer.at(part.name, index, op)
        try:
            if native is not None:  # D52 O2: search only (a native cache or build(..., native=)); same bytes
                mesh = _native_step(native, mesh, op, cfg)
            else:
                mesh = prims.make(op.params) if op.kind == "prim" else apply(mesh, op, cfg)
                mesh = mesh.finalize(cfg["planar_tol_m"])
                if mesh.has_coincident_faces(cfg["weld_distance_m"]):
                    raise KernelError("coincident_faces")
        except KernelError as e:
            e.part, e.op_index = part.name, index
            if prefix is not None:
                prefix.put(keys[index], (e.code, e.detail, index))
            raise
        if op.kind == "xform":
            rigid = _rigid(op.params) @ rigid
        if prefix is not None:
            prefix.put(keys[index], (mesh, rigid))
    return mesh, rigid


def _pose(part):
    """(index of the pose xform or None, whether its rotate is part of the pose).

    Same rule as search.params: the last xform, if no mirror op or radial array follows it (they
    work about the part's own origin); its rotate only if it is the last op (selectors after it
    depend on face normals). Every op that may follow is translation-equivariant, except the
    weld-grid rounding of `has_coincident_faces`, which the cached path runs on the pre-pose mesh:
    it can differ only for faces already within ~1 weld of each other (advisor: 0 of 1,800).
    """
    kinds = [op.kind for op in part.ops]
    if "xform" not in kinds:
        return None, False
    last = len(kinds) - 1 - kinds[::-1].index("xform")
    if any(op.kind == "mirror" or (op.kind == "array" and op.params["mode"] == "radial")
           for op in part.ops[last + 1:]):
        return None, False
    return last, last == len(kinds) - 1


def _frozen(value):
    if isinstance(value, dict):
        return tuple(sorted((k, _frozen(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_frozen(v) for v in value)
    return value


def _frozen_of(params, cache):
    """_frozen(params), memoised per params object (analyse's memo shares them across siblings; the entry holds the
    object, so its id is not reused while cached)."""
    memo = getattr(cache, "frozen", None)
    if memo is None:
        return _frozen(params)
    got = memo.get(id(params))
    if got is not None and got[0] is params:
        return got[1]
    value = _frozen(params)
    if len(memo) >= 200_000:
        memo.clear()
    memo[id(params)] = (params, value)
    return value


def _part_key(part, cache):
    """(ops with the pose taken out, pose 4x4, cache key) of a part."""
    index, with_rotate = _pose(part)
    ops, pose = part.ops, _EYE4.copy()
    if index is not None:
        p = ops[index].params
        pose = _rigid({"translate": p["translate"],
                       "rotate": p["rotate"] if with_rotate else [0.0, 0.0, 0.0]})
        stripped = dict(p, translate=[0.0, 0.0, 0.0])
        if with_rotate:
            stripped["rotate"] = [0.0, 0.0, 0.0]
        ops = list(ops)
        ops[index] = Op("xform", stripped)
    key = None
    if getattr(cache, "layout", None) is not None:  # K4 (D52 O2 run 2): one marshal call (exact types; see
        pairs = [(op.kind, op.params) for op in ops]  # validator.analyse), plain values only; else the tuple key
        if all(type(k) is str and _plain(v) for k, v in pairs):
            key = (part.name, marshal.dumps(pairs, 2))
    if key is None:
        key = (part.name, tuple((op.kind, _frozen(op.params) if j == index else _frozen_of(op.params, cache))
                                for j, op in enumerate(ops)))
    return ops, pose, key


def _cached(part, cfg, cache):
    """(pre-pose mesh, its rigid frame, pose 4x4, digest). mesh = pose @ pre-pose mesh."""
    if getattr(_observer, "uncached_only", False):  # cached ops replay without reporting: a trace must be uncached
        raise RuntimeError("build with a cache while width_nf.trace observes")
    memo = getattr(cache, "partkey", None)
    got = memo.get(id(part.ops)) if memo is not None else None
    if got is not None and got[0] is part.ops and got[1] == part.name:
        ops, pose, key = got[2]
    else:
        ops, pose, key = _part_key(part, cache)
        if memo is not None:  # analyse's memo shares part.ops across siblings; the entry holds it (no id reuse)
            if len(memo) >= 100_000:
                memo.clear()
            memo[id(part.ops)] = (part.ops, part.name, (ops, pose, key))
    hit = cache.get(key)
    if hit is None:
        try:
            mesh, rigid = _local(part, cfg, ops, cache.prefix, cache.native)
            hit = (mesh, rigid, mesh.digest())
        except KernelError as e:
            hit = (e.code, e.detail, e.op_index)
        cache.put(key, hit)
    if len(hit) == 3 and isinstance(hit[0], str):
        error = KernelError(hit[0], hit[1])
        error.part, error.op_index = part.name, hit[2]
        raise error
    mesh, rigid, digest = hit
    return mesh, rigid, pose, digest


def _suffix(axes):
    return "".join(f".mirror_{a}" for a in sorted(axes))


def _reflection(axes):
    m = _EYE4.copy()
    for a in axes:
        i = "xy".index(a)
        m[i, i] = -1
    return m


def _reflected(item, axes):
    m = _reflection(axes)
    verts = item.mesh.verts * np.diag(m)[:3]
    faces = item.mesh.faces
    if len(axes) % 2:
        faces = [f[::-1] for f in faces]
    return Mesh(verts, faces, item.mesh.seams), m @ item.frame @ m


def build(program, cfg, cache=None, *, native=None, prefix=None) -> list:
    """Return [PartMesh]: parts by depth then name, each followed by its mirror copies.

    With a BuildCache, meshes equal the plain build up to float noise and carry key/place. `native` (a
    polyzero.native.Arm; uncached builds only, for the equivalence guards): the native step, same bytes. `prefix` (a
    BuildCache's _PrefixLRU; uncached builds only): resume every part from its longest cached op prefix, transforms
    applied in op order, so the result is byte-identical to the plain build (a cached build moves poses: float noise)."""
    if (native is not None or prefix is not None) and cache is not None:
        raise ValueError("native / prefix: pass them on the BuildCache for a cached build")
    if _REFERENCE[0] or getattr(_observer, "uncached_only", False):  # the NF trace (width_nf) observer
        require_python(cache, native)
    if prefix is not None and getattr(_observer, "uncached_only", False):  # resumed ops would not be reported
        raise RuntimeError("build with a cache while width_nf.trace observes")
    errors, program = analyse(program, cfg, getattr(cache, "norm", None))
    if errors:
        raise IRError("; ".join(errors))
    if cache is not None and hasattr(cache, "layout"):
        return _build_cached(program, cfg, cache)
    by_name = {p.name: p for p in program.parts}

    def chain(part):
        while part is not None:
            yield part
            part = by_name.get(part.parent)

    order = sorted(program.parts, key=lambda p: (sum(1 for _ in chain(p)), p.name))
    frames, axes, out = {}, {}, []
    for part in order:
        outer = frames[part.parent] if part.parent else _EYE4.copy()
        if cache is None:
            mesh, rigid = _local(part, cfg, prefix=prefix, native=native)
            mesh = mesh.moved(outer)  # a new mesh: the prefix cache keeps the unplaced one
            key = place = None
        else:
            local, rigid, pose, key = _cached(part, cfg, cache)
            place = outer @ pose
            mesh = local.moved(place)
            rigid = pose @ rigid
        frames[part.name] = outer @ rigid
        axes[part.name] = {p.mirror for p in chain(part)} - {"none"}
        original = PartMesh(part.name, part.parent, part.color, mesh, frames[part.name], key, place)
        out.append(original)
        for size in range(1, len(axes[part.name]) + 1):
            for chosen in combinations(sorted(axes[part.name]), size):
                twin, frame = _reflected(original, chosen)
                parent = part.parent
                if parent:
                    parent += _suffix(set(chosen) & axes[parent])
                twin_key = twin_place = None
                if key is not None:  # faces are reversed for an odd count: axes go in the key
                    twin_key = key + "".join(chosen).encode()
                    twin_place = _reflection(chosen) @ place
                out.append(PartMesh(part.name + _suffix(chosen), parent, part.color,
                                    twin, frame, twin_key, twin_place))
    return out


def _layout(program, cache):
    """K3 (D52 O2 run 2): the part order (depth, then name) and each part's mirror axes + mirror copies, memoised on
    the BuildCache by the program's (name, parent, mirror) structure: the same values build() computes inline."""
    sig = tuple((p.name, p.parent, p.mirror) for p in program.parts)
    got = cache.layout.get(sig)
    if got is None:
        by_name = {p.name: p for p in program.parts}

        def chain(part):
            while part is not None:
                yield part
                part = by_name.get(part.parent)

        order = sorted(range(len(program.parts)),
                       key=lambda i: (sum(1 for _ in chain(program.parts[i])), program.parts[i].name))
        axes, plan = {}, []
        for i in order:
            part = program.parts[i]
            axes[part.name] = {p.mirror for p in chain(part)} - {"none"}
            twins = []
            for size in range(1, len(axes[part.name]) + 1):
                for chosen in combinations(sorted(axes[part.name]), size):
                    parent = part.parent
                    if parent:
                        parent += _suffix(set(chosen) & axes[parent])
                    twins.append((chosen, part.name + _suffix(chosen), parent, "".join(chosen).encode(),
                                  _reflection(chosen)))
            plan.append((i, tuple(twins)))
        got = tuple(plan)
        if len(cache.layout) >= 10_000:
            cache.layout.clear()
        cache.layout[sig] = got
    return got


def _build_cached(program, cfg, cache):
    """build() with a BuildCache (search): the same PartMeshes as build()'s cached branch, byte for byte. K1 (D52 O2
    run 2): an unchanged part (the same cached pre-pose mesh, rigid and pose objects under the same parent frame
    bytes) reuses its placed mesh, place and frame; those arrays are made read-only (shared between siblings)."""
    frames, out = {}, []
    parts = program.parts
    for i, twins in _layout(program, cache):
        part = parts[i]
        outer = frames[part.parent] if part.parent else _EYE4
        local, rigid, pose, key = _cached(part, cfg, cache)
        mk = (id(local), outer.tobytes())
        got = cache.placed.get(mk)
        if got is not None and got[0] is local and got[1] is rigid and got[2] is pose:
            place, mesh, frame, mirrored = got[3], got[4], got[5], got[6]
        else:
            place = outer @ pose
            mesh = local.moved(place)
            frame = outer @ (pose @ rigid)
            for a in (place, mesh.verts, frame):
                a.flags.writeable = False
            mirrored = {}
            if len(cache.placed) >= cache.limit:  # bounded like the part cache (D29)
                cache.placed.clear()
            cache.placed[mk] = (local, rigid, pose, place, mesh, frame, mirrored)
        frames[part.name] = frame
        made = mirrored.get((part.name, part.parent, part.color, id(twins)))  # K1: the same PartMeshes
        if made is not None and made[0] is twins and made[1].key == key:
            out.extend(made[1:])
            continue
        original = PartMesh(part.name, part.parent, part.color, mesh, frame, key, place)
        made = [twins, original]
        for chosen, name, parent, tag, m in twins:
            got = mirrored.get(chosen)  # K1: a mirror copy of the same placed mesh is the same copy
            if got is None:
                twin, tframe = _reflected(original, chosen)
                tplace = m @ place
                for a in (twin.verts, tframe, tplace):
                    a.flags.writeable = False
                got = mirrored[chosen] = (twin, tframe, tplace)
            made.append(PartMesh(name, parent, part.color, got[0], got[1], key + tag, got[2]))
        mirrored[(part.name, part.parent, part.color, id(twins))] = tuple(made)
        out.extend(made[1:])
    return out
