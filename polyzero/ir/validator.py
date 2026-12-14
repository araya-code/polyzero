"""Static checks on a program. Geometry checks (tri count etc.) belong to the kernel."""
import marshal
import re

from ..config import load_config
from .ops import normalise
from .schema import Op, Part, Program

NAME = re.compile(r"[a-z][a-z0-9_]*")
HEX_COLOR = re.compile(r"#[0-9A-Fa-f]{6}")
PART_MIRRORS = ("none", "x", "y")


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _chain(part, by_name):
    """The part and its ancestors, plus True if the chain loops."""
    chain, seen = [], set()
    while part is not None:
        if id(part) in seen:
            return chain, True
        seen.add(id(part))
        chain.append(part)
        part = by_name.get(part.parent) if isinstance(part.parent, str) else None
    return chain, False


_SCALAR = frozenset((str, int, float, bool, type(None)))


def _plain(value):
    """True if value is built only of dict (str keys) / list / tuple / str / int / float / bool / None (exact types,
    no subclasses): then repr(value) is an exact key (1 / 1.0 / True differ; floats round-trip, -0.0 and 0.0
    differ). numpy scalars and anything else are never memoised."""
    t = type(value)
    if t in _SCALAR:
        return True
    if t is dict:
        for k, x in value.items():
            if type(k) is not str or (type(x) not in _SCALAR and not _plain(x)):
                return False
        return True
    if t is list or t is tuple:
        for x in value:
            if type(x) not in _SCALAR and not _plain(x):
                return False
        return True
    return False


def _head(program):
    return (program.polyir_version, program.object, program.palette, program.budget)


def _shape(program):
    return ([(p.name, p.parent, p.color, p.material_slot, p.material, p.mirror) for p in program.parts],
            len(program.palette), program.budget)


def _fast_keys(program):
    """K2 memo keys of a program's header and part structure (name, parent, colour, material, mirror, palette size,
    budget: everything the program- and part-level checks read), or (None, None). marshal: exact types (see
    analyse); entries are stored only for plain values that passed, so a hit means the same plain values."""
    try:
        return b"H" + marshal.dumps(_head(program), 2), b"S" + marshal.dumps(_shape(program), 2)
    except (ValueError, TypeError):
        return None, None


def _ops_entry(part, cfg, memo):
    """The memo entry (normalise results, shared Op list, clean) of a part's ops, normalised and stored on a miss;
    None if the ops are not plain (never memoised)."""
    pairs = [(op.kind, op.params) for op in part.ops]
    try:
        key = marshal.dumps(pairs, 2)  # version 2: no refs, no interning flag (stable bytes)
    except (ValueError, TypeError):
        return None
    got = memo.get(key)
    if got is None:
        if not all(type(k) is str and _plain(v) for k, v in pairs):
            return None
        norm = [normalise(op.kind, op.params, cfg) for op in part.ops]
        clean = (bool(part.ops) and part.ops[0].kind == "prim" and len(part.ops) <= cfg["limits"]["max_ops_per_part"]
                 and all(not problems for _, problems in norm)
                 and all(op.kind != "prim" for op in part.ops[1:]))  # no op-level error in this part
        got = (norm, [Op(op.kind, params) for op, (params, _) in zip(part.ops, norm)], clean)
        if len(memo) >= 100_000:
            memo.clear()
            memo["cfg"] = cfg
        memo[key] = got
    return got


def _fast(program, cfg, memo):
    """K2 (D52 O2 run 2, search memo only): analyse's result for a program whose header and part structure were
    each seen in a program that passed every check, and whose every part's ops have no op-level error (normalised
    once per distinct ops value): the same normal form, without re-checking. None -> the full analyse (which then
    fills the memo)."""
    head, shape = _fast_keys(program)
    if head is None or head not in memo or shape not in memo:
        return None
    parts = []
    for part in program.parts:
        got = _ops_entry(part, cfg, memo)
        if got is None or not got[2]:
            return None
        parts.append(Part(part.name, got[1], part.parent, part.color, part.material_slot, part.mirror, part.material))
    return Program(program.object, program.polyir_version, [c.upper() for c in program.palette], program.budget,
                   sorted(parts, key=lambda p: p.name))


def analyse(program: Program, cfg=None, memo=None):
    """Return (errors, normal form). The normal form is None if there are errors.

    memo (D52 O2, search caches only): a dict holding every op's normalise(kind, params) per part, keyed by the
    exact ops value (repr of plain values); siblings share most parts. The normal form's params may then be shared
    objects: callers must not mutate them (build does not)."""
    cfg = load_config() if cfg is None else cfg
    if memo is not None:  # K2 (D52 O2 run 2): entries hold for one cfg object
        if memo.get("cfg") is not cfg:
            memo.clear()
            memo["cfg"] = cfg
        fast = _fast(program, cfg, memo)
        if fast is not None:
            return [], fast
    limits = cfg["limits"]
    errors = []

    def fail(path, message):
        errors.append(f"{path}: {message}")

    def check_name(path, value):
        if not (isinstance(value, str) and len(value) <= limits["name_max_len"]
                and NAME.fullmatch(value)):
            fail(path, f"name must be snake_case, at most {limits['name_max_len']} characters")

    version = cfg["polyir_version"]
    if not (_is_int(program.polyir_version) and program.polyir_version == version):
        fail("polyir_version", f"must be {version}")
    check_name("object", program.object)

    palette = program.palette
    if not (isinstance(palette, list) and 1 <= len(palette) <= limits["palette_max"]):
        fail("palette", f"must be a list of 1 to {limits['palette_max']} colours")
        palette = []
    for i, colour in enumerate(palette):
        if not (isinstance(colour, str) and HEX_COLOR.fullmatch(colour)):
            fail(f"palette[{i}]", "must look like #RRGGBB")

    tier = None
    if isinstance(program.budget, str):
        tier = cfg["budget_tiers"].get(program.budget)
    if tier is None:
        fail("budget", f"must be one of: {', '.join(cfg['budget_tiers'])}")

    by_name = {}
    for i, part in enumerate(program.parts):
        if isinstance(part.name, str):
            if part.name in by_name:
                fail(f"parts[{i}]({part.name}).name", "duplicate part name")
            else:
                by_name[part.name] = part

    parts, copies = [], 0
    for i, part in enumerate(program.parts):
        where = f"parts[{i}]({part.name})"
        check_name(f"{where}.name", part.name)

        chain, loops = _chain(part, by_name)
        if part.parent is not None:
            if not (isinstance(part.parent, str) and part.parent in by_name):
                fail(f"{where}.parent", f"no part named {part.parent!r}")
            elif loops:
                fail(f"{where}.parent", "parent chain has a cycle")
        # a mirrored part is copied together with its whole subtree
        copies += 2 ** len({p.mirror for p in chain if p.mirror in ("x", "y")})

        if not (_is_int(part.color) and 0 <= part.color < len(palette)):
            fail(f"{where}.color", "must be an index into the palette")
        if not (_is_int(part.material_slot) and part.material_slot == 0):
            fail(f"{where}.material_slot", "must be 0 in v1")
        if part.material != "":
            fail(f"{where}.material", "is reserved and must be empty in v1")
        if part.mirror not in PART_MIRRORS:
            fail(f"{where}.mirror", f"must be one of: {', '.join(PART_MIRRORS)}")

        if not part.ops or part.ops[0].kind != "prim":
            fail(f"{where}.ops", "the first op must be prim")
        if len(part.ops) > limits["max_ops_per_part"]:
            fail(f"{where}.ops", f"too many ops (max {limits['max_ops_per_part']})")

        # D52 O2 run 2 (K2): the memo is looked up by marshal bytes and holds plain values only. marshal refuses
        # subclasses of the core types and encodes the exact type (int / float / bool, -0.0, dict order), so equal
        # bytes of a plain entry mean a structurally identical exact-typed value; a buffer object (numpy scalar) is
        # written as bytes and can never equal a plain entry's encoding. Not plain -> normalised fresh, not stored.
        got = _ops_entry(part, cfg, memo) if memo is not None else None
        key = got is not None
        if got is None:
            norm = [normalise(op.kind, op.params, cfg) for op in part.ops]
            got = (norm, [Op(op.kind, params) for op, (params, _) in zip(part.ops, norm)])
        for j, (op, (_, problems)) in enumerate(zip(part.ops, got[0])):
            path = f"{where}.ops[{j}]({op.kind})"
            if j > 0 and op.kind == "prim":
                fail(path, "only one prim per part")
            for key_, message in problems:
                fail(f"{path}.{key_}" if key_ else path, message)
        ops = got[1] if key else list(got[1])  # memoised: the same ops list for every sibling

        parts.append(Part(part.name, ops, part.parent, part.color,
                          part.material_slot, part.mirror, part.material))

    if tier is not None and copies > tier["max_parts"]:
        fail("parts", f"{copies} parts after mirroring, "
                      f"max {tier['max_parts']} for tier '{program.budget}'")

    if errors:
        return errors, None
    if memo is not None:  # K2: this header and this part structure passed every check (plain values only)
        head, shape = _fast_keys(program)
        if head is not None and _plain(_head(program)) and _plain(_shape(program)):
            memo[head] = memo[shape] = True
    return [], Program(program.object, program.polyir_version,
                       [c.upper() for c in palette], program.budget,
                       sorted(parts, key=lambda p: p.name))


def validate(program: Program, cfg=None) -> list:
    """Return a list of problems; empty means valid."""
    return analyse(program, cfg)[0]
