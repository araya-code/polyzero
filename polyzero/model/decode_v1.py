"""Step-7 search-side state and the greedy decoder (STOP D, regression sets, 9(v)).

  TargetInfo.of(program, cfg)           the conditions + frame of a target: BEGIN (D, palette, budget), the target's
                                        built AABB centre / diagonal, its bounding-sphere frame and its canvas (fold)
  prefix_inputs(tokens, tgt, cfg)       the model's inputs after a token prefix, from the prefix ALONE (what search
                                        has); tests/test_decode_v1.py: = samples.program_samples at every expert
                                        position (training == search)
  greedy(model, tgt, cfg)               greedy decode (policy + residuals + legality masks), no refine, no value

The open part's local ops = the last part of decode(prefix + [zero POSE, END]) in the parent pose frame (a zero
xform is dropped, so no POSE op is added; the open part's ops never depend on its pose).
"""
import math

import numpy as np

from ..kernel import build
from ..kernel.build import _local
from ..kernel.mesh import KernelError
from ..kernel.width_fit import op_wmax
from ..ir.schema import IRError, Part, Program
from ..render import frame
from . import actions as A
from . import fields as F
from . import legality as L
from . import width_mask as W
from .part_features import N_IN, part_features
from .samples import _rgb
from .state import open_part_features, state_canvas


class TargetInfo:
    def __init__(self, begin, centre, d, sphere, canvas):
        self.begin, self.centre, self.d, self.sphere, self.canvas = begin, centre, d, sphere, canvas

    @classmethod
    def of(cls, program, cfg, t=None):
        c = F.codec_options(t or F.table())
        dec = A.decode(A.encode(program, cfg, c=c), cfg, c=c)
        tokens = A.encode(dec, cfg, c=c)
        built = build(dec, cfg)
        v = np.concatenate([m.mesh.verts for m in built])
        lo, hi = v.min(0), v.max(0)
        sphere = frame(v)
        return cls(tokens[0], (lo + hi) / 2, float(np.linalg.norm(hi - lo)), sphere,
                   state_canvas(built, *sphere, cfg))


def _zero_pose(q):
    return {"t": "POSE", "translate": q.vlin([0.0, 0.0, 0.0]), "rotate": [q.rot(0.0)] * 3}


def prefix_inputs(tokens, tgt, cfg, t=None, cache=None, bc=None):
    """Sample dict (samples.program_samples' keys except y / masks / first / n_parts) after `tokens`, plus the open
    part's local ops ("local_ops", or None). cache: dict for the committed canvas / features by committed count (one
    token lineage: copy it per child). bc: a kernel BuildCache for every build (search; None = the reference build)."""
    t = t or F.table()
    c = F.codec_options(t)
    cache = {} if cache is None else cache
    d = tokens[0]["D"]
    q = A.Q(d, c)
    poses = [j for j, x in enumerate(tokens) if x["t"] == "POSE"]
    n_posed = len(poses)
    if n_posed not in cache:
        if n_posed:
            done = A.decode(tokens[:poses[-1] + 1] + [{"t": "END"}], cfg, c=c)
            built = build(done, cfg, bc)
            feats, _, parents = part_features(done, built, centre=tgt.centre, d=tgt.d)
            canvas = state_canvas(built, *tgt.sphere, cfg)
        else:
            feats, parents = np.zeros((0, N_IN)), np.zeros(0, np.int64)
            canvas = state_canvas([], *tgt.sphere, cfg)
        cache[n_posed] = (feats, parents, canvas)
    feats, parents, canvas = cache[n_posed]
    starts = [j for j, x in enumerate(tokens) if x["t"] == "PART"]
    part_start = starts[-1] if starts and (not poses or starts[-1] > poses[-1]) else None
    open_feat, open_rows, local_ops = np.zeros(N_IN), [], None
    if part_start is not None:
        rows = F.flatten(tokens, cfg)
        by = {}
        for i, f, k, r in rows:
            by.setdefault(i, []).append((f, k, r))
        open_rows = [by[j] for j in range(part_start, len(tokens))]
        if len(tokens) - part_start > 1:  # PRIM emitted
            cp = {**c, "pose_frame": "parent"}
            prog = A.decode(tokens + [_zero_pose(A.Q(d, cp))] + [{"t": "END"}], cfg, c=cp)
            part = prog.parts[-1]
            local_ops = list(part.ops)
            open_feat = open_part_features(part, local_ops, d, tokens[0]["palette"], tokens[0]["budget"], cfg, bc)
        else:
            open_feat[48] = 1.0
    pal = tokens[0]["palette"]
    return {"i": len(tokens), "parts": feats, "parents": parents, "open": open_feat, "open_rows": open_rows,
            "state": canvas, "target": tgt.canvas, "palette": _rgb(pal), "pal_n": min(len(pal), 8),
            "budget": tokens[0]["budget"], "logd": math.log(d), "local_ops": local_ops}


def mask_fn_for(tokens, s, cfg, t, pmax, bc=None):
    """Legality for BrainV1.greedy_token after `tokens` (s = prefix_inputs): token types, colour, pointer (model
    layout: root first), rule-B widths (w_max on the open part's local mesh)."""
    c = F.codec_options(t)
    d = tokens[0]["D"]

    def fn(typ, key, rows):
        if typ is None:
            return L.next_types(tokens, t)
        base = key.split(".")[0].split("[")[0]
        if typ == "PART" and base == "parent":
            m = L.field_mask(tokens, typ, key, t)
            return np.concatenate([m[pmax:], m[:len(s["parts"])]])
        if typ == "PART" and base == "colour":
            return L.field_mask(tokens, typ, key, t)
        if typ == "OP" and "." not in key and s["local_ops"] and any(f == "kind" for f, _, _ in rows):
            kind = _value(t, typ, rows, "kind")
            if (typ, kind, base) in L.WIDTH_FIELDS:
                sel = _value(t, typ, rows, "edges" if kind == "bevel" else "faces")
                mesh, _ = _local(Part("open", s["local_ops"], None, 0, 0, "none"), cfg,
                                 native=None if bc is None else bc.native)
                wmax, _ = op_wmax(mesh, kind, sel, cfg, W.top_width(d, c), W.edges(d, c))
                return L.field_mask(tokens, typ, key, t, d=d, wmax=wmax, c=c, kind=kind)
        return None
    return fn


def _value(t, typ, rows, name):
    k = next(k for f, k, _ in rows if f == name)
    return F.classes(t, t["tokens"][typ]["fields"][name])[k]


def _reason(msg):
    """The IR error with part indices and numbers stripped, for counting."""
    import re
    return re.sub(r"\[\d+\]|\(p\d+\)|\d+", "", msg.split(";")[0])[:80]


def greedy(model, tgt, cfg, t=None, max_tokens=600):
    """-> (program or None, tokens, reason). Greedy over the conditional heads with legality masks."""
    from .samples import collate
    t = t or F.table()
    c = F.codec_options(t)
    tokens = [dict(tgt.begin)]
    cache = {}
    while len(tokens) < max_tokens:
        try:
            s = prefix_inputs(tokens, tgt, cfg, t, cache)
        except IRError as e:  # a legality gap (not masked yet): counted by reason, R13
            return None, tokens, "ir:" + _reason(str(e))
        except KernelError as e:  # a prefix that does not build (geometry): counted
            return None, tokens, "kernel:" + _reason(str(e))
        s.update(y=[("token", 0, None)], masks={"token": L.next_types(tokens, t)}, first=len(tokens) == 1, n_parts=1)
        b = collate([s], t)[0]
        rows = model.greedy_token(b, mask_fn_for(tokens, s, cfg, t, model.pmax))
        tok = F.unflatten([(0, f, k, r) for f, k, r in rows], tokens[0]["D"], cfg)[0]
        tokens.append(tok)
        if tok["t"] == "END":
            try:
                return A.decode(tokens, cfg, c=c), tokens, None
            except Exception as e:  # noqa: BLE001 - counted by the caller
                return None, tokens, f"decode:{type(e).__name__}"
    return None, tokens, "max_tokens"
