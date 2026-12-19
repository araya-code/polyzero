"""actions_v1 head fields: tokens <-> [(token index, field, class, residual)] by the field table
(docs/m2/actions_v1_fields.yaml, step-7 advisor review Q1, evidence (b)).

Row 0 of every token is ("token", type index); then its fields by table name. A class is an integer the head predicts; a residual is in step units of its quantiser (bins fields only) and a head
predicts it in [-0.5, 0.5]. `unflatten(flatten(t)) == t` for every token list of the seen sets (tests/test_fields.py);
with every residual zeroed, `unflatten` gives the codec's bins-only tokens (decode(..., residuals=False) equal).
Translate classes split into coarse = k // fine and fine = k % fine (fine conditioned on coarse).
"""
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import yaml

from ..config import DEFAULT_PATH
from ..ir.canon import canonical
from .actions import Q, decode

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "docs/m2/actions_v1_fields.yaml"
TYPES = ("BEGIN", "PART", "PRIM", "PRE", "OP", "ARRAY", "MIRROR_OP", "POSE", "END")
# the token-type grammar: which types may follow a type (PRE only right after PRIM; END only after POSE)
AFTER = {
    "BEGIN": ("PART",),
    "PART": ("PRIM",),
    "PRIM": ("PRE", "OP", "ARRAY", "MIRROR_OP", "POSE"),
    "PRE": ("OP", "ARRAY", "MIRROR_OP", "POSE"),
    "OP": ("OP", "ARRAY", "MIRROR_OP", "POSE"),
    "ARRAY": ("OP", "ARRAY", "MIRROR_OP", "POSE"),
    "MIRROR_OP": ("OP", "ARRAY", "MIRROR_OP", "POSE"),
    "POSE": ("PART", "END"),
    "END": (),
}
SELECTOR = {"PRIM": "type", "OP": "kind", "ARRAY": "mode"}  # the field that picks the token's variant


@lru_cache(maxsize=4)
def _read(path, stamp, expected_sha=None):
    data = path.read_bytes()
    if expected_sha is not None and hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"actions_v1 table sha256 mismatch: {path}")
    return yaml.safe_load(data)


def _stamp(path):
    st = path.stat()
    return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def table(path=None):
    path = TABLE if path is None else Path(path).resolve()
    expected = None
    if path == TABLE:
        action_cfg = _read(DEFAULT_PATH, _stamp(DEFAULT_PATH))["model"]["actions_v1"]
        if ROOT / action_cfg["table"] != path or not action_cfg["table_sha256"]:
            raise ValueError("invalid default actions_v1 table configuration")
        expected = action_cfg["table_sha256"]
    return _read(path, _stamp(path), expected)


def codec_options(t):
    """The actions.py codec options the table stands for."""
    q = t["quant"]
    return {"translate_bins": q["translate"]["bins"], "translate_range": q["translate"]["range"],
            "size_bins": q["size"]["bins"], "size_range": q["size"]["range"],
            "length_bins": q["length"]["bins"], "length_range": q["length"]["range"],
            "rotate_step_deg": q["rotate"]["step_deg"], "unit_bins": q["unit"]["bins"], "pose_frame": t["pose_frame"]}


def classes(t, spec):
    """The class list of a cat field (values in the codec's token form)."""
    if "range" in spec:
        lo, hi = spec["range"]
        return list(range(lo, hi + 1))
    c = spec["classes"]
    c = t[c] if isinstance(c, str) else list(c)
    if spec.get("ring_max") is not None:
        c = c + [f"ring_{i}" for i in range(spec["ring_max"] + 1)]
    return c


class Steps:
    """Step sizes (in the codec's residual units) of each quantiser, for one program's D."""

    def __init__(self, d, c, cfg):
        q = Q(d, c).c
        self.c, self.cfg = q, cfg
        t0, t1 = q["translate_range"]
        self.translate = (t1 - t0) * d / (q["translate_bins"] - 1)
        self.size = (math.log(q["size_range"][1]) - math.log(q["size_range"][0])) / (q["size_bins"] - 1)
        self.length = (math.log(q["length_range"][1]) - math.log(q["length_range"][0])) / (q["length_bins"] - 1)
        self.rotate = q["rotate_step_deg"]

    def of(self, spec):
        if spec["quant"] == "unit":
            top = spec.get("top", 1.0)
            top = self.cfg["limits"][top] if isinstance(top, str) else top
            return top / self.c["unit_bins"]
        return getattr(self, spec["quant"])


def _variant(tok):
    f = SELECTOR.get(tok["t"])
    return tok[f] if f else None


def _active(spec, variant):
    return "when" not in spec or variant in spec["when"]


def flatten(tokens, cfg, path=None):
    """[(i, field, class, residual)] of a token list; residual None for non-bins heads. Raises ValueError on a value
    outside the table (counted and excluded by the caller, R13)."""
    t = table(path)
    st = Steps(tokens[0]["D"], codec_options(t), cfg)
    out = []
    for i, tok in enumerate(tokens):
        typ = tok["t"]
        if typ not in TYPES:
            raise ValueError(f"token {i}: unknown type {typ}")
        if i and typ not in AFTER[tokens[i - 1]["t"]]:
            raise ValueError(f"token {i}: {typ} after {tokens[i - 1]['t']}")
        out.append((i, "token", TYPES.index(typ), None))
        spec_t = t["tokens"][typ]
        var = _variant(tok)
        for name in spec_t["order"]:
            spec = spec_t["fields"][name]
            if not _active(spec, var):
                continue
            v = tok[name]
            out += _flat_field(t, st, i, name, spec, v)
    return out


def _flat_field(t, st, i, name, spec, v):
    head = spec["head"]
    if head == "pointer":
        return [(i, name, t["parts_max"] if v is None else v, None)]
    if head == "cat":
        cl = classes(t, spec)
        if v not in cl:
            raise ValueError(f"token {i}: {name}={v!r} not in the table")
        return [(i, name, cl.index(v), None)]
    out = []
    if spec.get("present"):
        out.append((i, f"{name}.present", int(v is not None), None))
        if v is None:
            return out
    if spec["quant"] == "length":
        if spec.get("sign"):
            out.append((i, f"{name}.sign", int(v["sign"] < 0), None))
        elif v["sign"] != 1:
            raise ValueError(f"token {i}: {name} negative without a sign head")
        v = [v["bin"]]
    elif spec["quant"] == "unit" or "axes" not in spec:
        v = [v]
    step = st.of(spec)
    for a, (k, r) in enumerate(v):
        f = f"{name}[{a}]" if "axes" in spec else name
        if spec["quant"] == "translate":
            fine = t["quant"]["translate"]["fine"]
            out += [(i, f"{f}.coarse", k // fine, None), (i, f"{f}.fine", k % fine, r / step)]
        else:
            out.append((i, f, k, r / step))
    return out


def unflatten(rows, d, cfg, path=None):
    """Token list of flatten() rows (`d` = the program's D, a condition like BEGIN's palette and budget, which this
    module does not predict: BEGIN comes back as {"t": "BEGIN", "D": d})."""
    t = table(path)
    st = Steps(d, codec_options(t), cfg)
    by = {}
    for i, f, k, r in rows:
        by.setdefault(i, []).append((f, k, r))
    tokens = []
    for i in sorted(by):
        fs = by[i]
        assert fs[0][0] == "token"
        typ = TYPES[fs[0][1]]
        tok = {"t": typ}
        vals = {}
        for f, k, r in fs[1:]:
            vals[f] = (k, r)
        spec_t = t["tokens"][typ]
        for name in spec_t["order"]:
            spec = spec_t["fields"][name]
            var = _variant(tok) if name != SELECTOR.get(typ) else None
            if name != SELECTOR.get(typ) and not _active(spec, var):
                continue
            tok[name] = _unflat_field(t, st, name, spec, vals)
        if typ == "BEGIN":
            tok["D"] = d
        tokens.append(tok)
    return tokens


def _unflat_field(t, st, name, spec, vals):
    head = spec["head"]
    if head == "pointer":
        k = vals[name][0]
        return None if k == t["parts_max"] else k
    if head == "cat":
        return classes(t, spec)[vals[name][0]]
    if spec.get("present") and not vals[f"{name}.present"][0]:
        return None
    step = st.of(spec)
    axes = spec.get("axes")
    kr = []
    for a in range(axes or 1):
        f = f"{name}[{a}]" if axes else name
        if spec["quant"] == "translate":
            fine = t["quant"]["translate"]["fine"]
            k = vals[f"{f}.coarse"][0] * fine + vals[f"{f}.fine"][0]
            kr.append((k, vals[f"{f}.fine"][1] * step))
        else:
            kr.append((vals[f][0], vals[f][1] * step))
    if spec["quant"] == "length":
        sign = -1 if spec.get("sign") and vals[f"{name}.sign"][0] else 1
        return {"sign": sign, "bin": kr[0]}
    return kr if axes else kr[0]


def zero_residuals(rows):
    return [(i, f, k, None if r is None else 0.0) for i, f, k, r in rows]


def check_roundtrip(tokens, cfg, c, *, decoded=None):
    """Return the dataset rejection code for the table round trip, or None."""
    tolerance = 1e-9
    try:
        rows = flatten(tokens, cfg)
        back = unflatten(rows, tokens[0]["D"], cfg)
        # BEGIN's palette and budget are conditions outside the field rows.
        back[0].update(palette=tokens[0]["palette"], budget=tokens[0]["budget"])
        for src, dst in zip(tokens, back, strict=True):
            if src["t"] != dst["t"] or src.keys() != dst.keys():
                return "codec:table"
        if back[0] != tokens[0]:
            return "codec:table"
        for src, dst in zip(rows, flatten(back, cfg), strict=True):
            if src[:3] != dst[:3] or (src[3] is None) != (dst[3] is None):
                return "codec:table"
            if src[3] is not None and not math.isclose(src[3], dst[3], rel_tol=0, abs_tol=tolerance):
                return "codec:table"
        if any(r is not None and abs(r) > 0.5 + tolerance for _, _, _, r in rows):
            return "codec:residual"
        if decoded is None:
            decoded = decode(tokens, cfg, c=c)
        restored = decode(back, cfg, c=c)
        if json.dumps(canonical(restored, cfg), sort_keys=True) != json.dumps(canonical(decoded, cfg), sort_keys=True):
            return "codec:table"
    except (ArithmeticError, AssertionError, TypeError, ValueError, LookupError):
        return "codec:table"
    return None


def head_specs(t=None, cfg=None):
    """Ordered heads of the table: [(token type, key, classes, residual?, when)] with key as flatten() names it
    (`size[0]`, `translate[1].coarse`, `distance.sign`, ...). `classes` for bins heads = the quantiser's bins (for
    translate: coarse = bins / fine, fine = fine); unit bins with a `top` from cfg limits need no cfg here."""
    t = t or table()
    out = []
    for typ in TYPES:
        spec_t = t["tokens"][typ]
        for name in spec_t["order"]:
            spec = spec_t["fields"][name]
            when = tuple(spec.get("when", ()))
            if spec["head"] == "pointer":
                out.append((typ, name, t["parts_max"] + 1, False, when))
                continue
            if spec["head"] == "cat":
                out.append((typ, name, len(classes(t, spec)), False, when))
                continue
            if spec.get("present"):
                out.append((typ, f"{name}.present", 2, False, when))
            if spec.get("sign"):
                out.append((typ, f"{name}.sign", 2, False, when))
            q = t["quant"][spec["quant"]]
            for a in range(spec.get("axes", 1)):
                f = f"{name}[{a}]" if "axes" in spec else name
                if spec["quant"] == "translate":
                    out += [(typ, f"{f}.coarse", q["bins"] // q["fine"], False, when),
                            (typ, f"{f}.fine", q["fine"], True, when)]
                elif spec["quant"] == "rotate":
                    out.append((typ, f, round(360 / q["step_deg"]), True, when))
                else:
                    out.append((typ, f, q["bins"], True, when))
    return out
