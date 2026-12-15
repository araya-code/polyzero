"""Step-7 search-side state and policy decoders (STOP D, regression sets, 9(v)).

  TargetInfo.of(program, cfg)           the conditions + frame of a target: BEGIN (D, palette, budget), the target's
                                        built AABB centre / diagonal, its bounding-sphere frame and its canvas (fold)
  prefix_inputs(tokens, tgt, cfg)       the model's inputs after a token prefix, from the prefix ALONE (what search
                                        has); tests/test_decode_v1.py: = samples.program_samples at every expert
                                        position (training == search)
  greedy(model, tgt, cfg)               greedy decode (policy + residuals + legality masks), no refine, no value
  beam(model, tgt, cfg, B, K)           token-level search by total policy log-probability

The open part's local ops = the last part of decode(prefix + [zero POSE, END]) in the parent pose frame (a zero
xform is dropped, so no POSE op is added; the open part's ops never depend on its pose).
"""
import json
import math
from dataclasses import dataclass
from functools import cache as memoize
from time import perf_counter

import numpy as np
import torch

from ..kernel import build
from ..kernel.build import BuildCache, _local
from ..kernel.mesh import KernelError
from ..kernel.width_fit import op_wmax
from ..ir.schema import IRError, Part
from ..render import frame
from . import actions as A
from . import fields as F
from . import legality as L
from . import width_mask as W
from .part_features import N_IN, part_features
from .samples import _rgb, collate, expert_tokens
from .state import build_prefix, open_part_features, state_canvas


class TargetInfo:
    def __init__(self, begin, centre, d, sphere, canvas):
        self.begin, self.centre, self.d, self.sphere, self.canvas = begin, centre, d, sphere, canvas

    @classmethod
    def of(cls, program, cfg, t=None):
        tokens, dec = expert_tokens(program, cfg, F.codec_options(t or F.table()))
        return cls.from_built(tokens[0], build(dec, cfg), cfg)

    @classmethod
    def from_built(cls, begin, built, cfg):
        v = np.concatenate([m.mesh.verts for m in built])
        lo, hi = v.min(0), v.max(0)
        sphere = frame(v)
        return cls(begin, (lo + hi) / 2, float(np.linalg.norm(hi - lo)), sphere,
                   state_canvas(built, *sphere, cfg))


def _zero_pose(q):
    return {"t": "POSE", "translate": q.vlin([0.0, 0.0, 0.0]), "rotate": [q.rot(0.0)] * 3}


def prefix_inputs(tokens, tgt, cfg, t=None, cache=None, bc=None):
    """Sample dict (samples.program_samples' keys except y / masks / first / n_parts) after `tokens`, plus the open
    part's local ops ("local_ops", or None). cache: dict for committed canvases and features, keyed by the target
    and committed token prefix. Use one cache per config and codec. bc: a kernel BuildCache for every build."""
    t = t or F.table()
    c = F.codec_options(t)
    cache = {} if cache is None else cache
    d = tokens[0]["D"]
    posed = max((j for j, x in enumerate(tokens) if x["t"] == "POSE"), default=0)
    committed = tokens[:posed + 1] if posed else []
    key = tgt, json.dumps(committed, sort_keys=True, separators=(",", ":"))
    if key not in cache:
        if committed:
            done = A.decode(committed + [{"t": "END"}], cfg, c=c)
            built = build_prefix(done, cfg, bc)
            feats, _, parents = part_features(done, built, centre=tgt.centre, d=tgt.d)
            canvas = state_canvas(built, *tgt.sphere, cfg)
        else:
            feats, parents = np.zeros((0, N_IN)), np.zeros(0, np.int64)
            canvas = state_canvas([], *tgt.sphere, cfg)
        cache[key] = (feats, parents, canvas)
    feats, parents, canvas = cache[key]
    part_start = next((j for j in range(posed + 1, len(tokens)) if tokens[j]["t"] == "PART"), None)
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


def width_limits_for(tokens, s, cfg, t, bc=None):
    """Cache rule-B width limits for the selectors of one open part."""
    c = F.codec_options(t)
    d = tokens[0]["D"]

    @memoize
    def mesh():
        part = Part("open", s["local_ops"], None, 0, 0, "none")
        return _local(part, cfg, native=None if bc is None else bc.native)[0]

    @memoize
    def probes():
        return W.top_width(d, c), W.edges(d, c)

    @memoize
    def limit(kind, selector):
        return op_wmax(mesh(), kind, selector, cfg, *probes())[0]

    return limit


def mask_fn_for(tokens, s, cfg, t, pmax, bc=None, width_limit=None):
    """Legality for BrainV1.topk_tokens after `tokens` (s = prefix_inputs): token types, colour, pointer (model
    layout: root first), part mirror, rule-B widths (w_max on the open part's local mesh)."""
    c = F.codec_options(t)
    d = tokens[0]["D"]
    width_limit = width_limit or width_limits_for(tokens, s, cfg, t, bc)
    op_fields = t["tokens"]["OP"]["fields"]
    width_only = {"inset": "faces", "bevel": "edges"}

    @memoize
    def bins(kind, selector):
        return W.legal_bins(d, width_limit(kind, selector), c)

    def selectors(kind, field):
        return np.asarray([any(bins(kind, x)) for x in F.classes(t, op_fields[field])], bool)

    def fn(typ, key, rows):
        if typ is None:
            return L.next_types(tokens, t)
        base = key.split(".")[0].split("[")[0]
        if typ == "PART" and base == "parent":
            m = L.field_mask(tokens, typ, key, t)
            return np.concatenate([m[pmax:], m[:len(s["parts"])]])
        if typ == "PART" and base == "colour":
            return L.field_mask(tokens, typ, key, t)
        if typ == "PART" and base == "mirror":
            parent = next(k for f, k, _ in rows if f == "parent")  # already in legality layout
            return L.field_mask(tokens, typ, key, t, parent=parent)
        if typ == "OP" and s["local_ops"]:
            if key == "kind":
                return np.asarray([k not in width_only or any(any(bins(k, x)) for x in
                                   F.classes(t, op_fields[width_only[k]]))
                                   for k in F.classes(t, op_fields["kind"])], bool)
            if not any(f == "kind" for f, _, _ in rows):
                return None
            kind = _value(t, typ, rows, "kind")
            if width_only.get(kind) == key:
                return selectors(kind, key)
            if (typ, kind, base) in L.WIDTH_FIELDS:
                sel = _value(t, typ, rows, "edges" if kind == "bevel" else "faces")
                m = bins(kind, sel)
                return np.asarray([True, any(m)] if key == "inset.present" else m, bool)
        return None
    return fn


def _value(t, typ, rows, name):
    k = next(k for f, k, _ in rows if f == name)
    return F.classes(t, t["tokens"][typ]["fields"][name])[k]


def _cap_token(tok, d, c, width_limit):
    if tok["t"] != "OP" or tok["kind"] not in ("inset", "bevel", "extrude"):
        return tok
    kind = tok["kind"]
    field = "inset" if kind == "extrude" else "width"
    width = tok[field]
    if width is None:
        return tok
    k, r = width["bin"]
    wmax = width_limit(kind, tok["edges" if kind == "bevel" else "faces"])
    if not W.op_legal(wmax) or W.bottom4(d, k, c) > W.floor4(wmax):
        return None
    if W.top4(d, k, c) > W.floor4(wmax):
        r = min(W.clip_residual(d, r, c), W.max_residual(d, k, wmax, c))
        tok[field] = {**width, "bin": (k, r)}
    return tok


def _reason(msg):
    """The IR error with part indices and numbers stripped, for counting."""
    import re
    return re.sub(r"\[\d+\]|\(p\d+\)|\d+", "", msg.split(";")[0])[:80]


def greedy(model, tgt, cfg, t=None, max_tokens=600):
    """-> (program or None, tokens, reason). Greedy over the conditional heads with legality masks."""
    result = beam(model, tgt, cfg, B=1, K=1, t=t, max_tokens=max_tokens, native=None)
    if not result.finished:
        return None, result.tokens, result.reason
    _, tokens, program = result.finished[0]
    return program, tokens, None


FALLBACK_K = 16  # field beam when a narrower one ends with no legal token


@dataclass
class BeamResult:
    finished: list  # (logp, tokens, program) or (score, logp, V, tokens, program), best first
    dead: dict
    tokens: list  # first dead candidate if none finished
    reason: str | None
    stats: dict


@torch.no_grad()
def beam(model, tgt, cfg, B=8, K=16, t=None, max_tokens=600, native="scalar", value_weight=0.0,
         timing=False) -> BeamResult:
    """Keep B live prefixes and the best B completions. K is the field beam inside each next token.
    With value_weight > 0, children rank by score = logp + value_weight * V (V clipped to [0, 1]) and finished
    stores (score, logp, V, tokens, program); value_weight = 0 keeps the policy-only path and layout."""
    if B < 1 or K < 1:
        raise ValueError("B and K must be positive")
    if not math.isfinite(value_weight) or value_weight < 0:
        raise ValueError("value_weight must be finite and non-negative")
    value_weight = float(value_weight)
    use_value = value_weight > 0.0
    if use_value and getattr(model, "_missing_value_weights", None):
        raise ValueError(
            f"value_weight > 0 requires value weights in checkpoint (missing {model._missing_value_weights[:3]})"
        )
    t = t or F.table()
    c = F.codec_options(t)
    bc = None if native is None else BuildCache(cfg, prefix=True, native=native)
    stats = dict(steps=0, expansions=0, children_tried=0, deduped=0, max_live=0)
    if use_value:
        stats.update(leaves_valued=0, value_calls=0)
    if timing:
        sec = dict(trunk=0.0, build=0.0, value=0.0, mask=0.0)
        stats["seconds"] = sec
    result = BeamResult([], {}, [], None, stats)

    def dead(tokens, reason):
        result.dead[reason] = result.dead.get(reason, 0) + 1
        if result.reason is None:
            result.tokens, result.reason = tokens, reason

    def build_state(tokens, cache):
        if len(tokens) >= max_tokens:
            dead(tokens, "max_tokens")
            return None
        t0 = perf_counter() if timing else 0.0
        try:
            return prefix_inputs(tokens, tgt, cfg, t, cache, bc)
        except IRError as e:
            dead(tokens, "ir:" + _reason(str(e)))
        except KernelError as e:
            dead(tokens, "kernel:" + _reason(str(e)))
        finally:
            if timing:
                sec["build"] += perf_counter() - t0
        return None

    def decode_end(tokens):
        try:
            return A.decode(tokens, cfg, c=c)
        except Exception as e:  # noqa: BLE001 - count every failed final decode
            dead(tokens, f"decode:{type(e).__name__}")
            return None

    def make_mask_fn(tokens, s, width_limit):
        t0 = perf_counter() if timing else 0.0
        fn = mask_fn_for(tokens, s, cfg, t, model.pmax, bc, width_limit)
        if not timing:
            return fn
        sec["mask"] += perf_counter() - t0

        def timed_fn(typ, key, rows):
            t1 = perf_counter()
            try:
                return fn(typ, key, rows)
            finally:
                sec["mask"] += perf_counter() - t1

        return timed_fn

    def expand_child(seen, tokens, cache, rows, width_limit):
        stats["children_tried"] += 1
        d = tokens[0]["D"]
        tok = F.unflatten([(0, f, k, r) for f, k, r in rows], d, cfg)[0]
        tok = _cap_token(tok, d, c, width_limit)
        if tok is None:
            return None
        if tok in seen:
            stats["deduped"] += 1
            return None
        seen.append(tok)
        child_tokens = tokens + [tok]
        if tok["t"] == "END":  # END at exactly max_tokens still finishes
            program = decode_end(child_tokens)
            return None if program is None else (child_tokens, program, None, None)
        child_cache = cache.copy()
        child_s = build_state(child_tokens, child_cache)
        return None if child_s is None else (child_tokens, None, child_cache, child_s)

    def score_children(rank, tokens, logp, cache, s, open_state, batch, choices, trunk, width_limit):
        seen, surviving = [], []
        # Equal capped tokens have equal value inputs. Keep the most likely spelling before valuing them.
        for child_rank, (rows, lp) in sorted(enumerate(choices), key=lambda x: -x[1][1]):
            built = expand_child(seen, tokens, cache, rows, width_limit)
            if built is None:
                continue
            child_tokens, program, child_cache, child_s = built
            open_feat = np.zeros(N_IN) if child_s is None else child_s["open"]
            canvas = s["state"] if child_s is None else child_s["state"]
            step_rows = child_s["open_rows"][-1] if (child_s is not None and child_s["open_rows"]) else rows
            surviving.append((child_rank, logp + float(lp), child_tokens, program, child_cache, child_s,
                              open_feat, canvas, step_rows))
        if not surviving:
            return []
        t0 = perf_counter() if timing else 0.0
        _, _, h, pad = trunk
        dev = h.device
        n = len(surviving)
        open_states = torch.stack([model.open_step(open_state, x[8]) for x in surviving]).to(dev)
        child_inputs = {
            "open_feat": torch.as_tensor(np.stack([x[6] for x in surviving]), dtype=torch.float32, device=dev),
            "open_state": open_states,
            "state": torch.as_tensor(np.stack([x[7] for x in surviving]), device=dev),
            "target": batch["target"].to(dev).expand(n, -1, -1, -1),
            "palette": batch["palette"].to(dev).expand(n, -1, -1),
        }
        vals = model.value_shared(h, pad, child_inputs)
        if not torch.isfinite(vals).all():
            raise FloatingPointError("the value head returned a non-finite value")  # clipping would hide it as 0
        stats["value_calls"] += 1
        stats["leaves_valued"] += n
        if timing:
            sec["value"] += perf_counter() - t0
        out = []
        for idx, (child_rank, child_logp, child_tokens, program, child_cache, child_s, _, _, _) in enumerate(surviving):
            v = min(1.0, max(0.0, float(vals[idx])))
            out.append((child_logp + value_weight * v, rank, child_rank, child_logp, v, child_tokens,
                        program, child_cache, child_s, open_states[idx]))
        return out

    live = []
    root_cache = {}
    root_s = build_state([dict(tgt.begin)], root_cache)
    if root_s is not None:
        live.append((0.0, [dict(tgt.begin)], root_cache, root_s, None))  # no open part yet: open_step starts at zeros
        stats["max_live"] = 1

    while live:
        stats["steps"] += 1
        children = []
        for rank, (logp, tokens, cache, s, open_state) in enumerate(live):
            width_limit = width_limits_for(tokens, s, cfg, t, bc)
            fn = make_mask_fn(tokens, s, width_limit)
            s.update(y=[("token", 0, None)], masks={"token": fn(None, "token", [])},
                     first=len(tokens) == 1, n_parts=1)
            stats["expansions"] += 1
            batch = collate([s], t)[0]
            mask_before = sec["mask"] if timing else 0.0
            t0 = perf_counter() if timing else 0.0
            try:
                choices, trunk = model.topk_tokens(batch, fn, K)
                if not choices and K < FALLBACK_K:
                    # Every one of the K field paths hit an illegal width: take the best legal token, don't die.
                    choices = model.topk_tokens(batch, fn, FALLBACK_K, trunk)[0][:K]
            except KernelError as e:
                # An unbuildable open part is flagged in s, but measuring a width rebuilds it.
                dead(tokens, "kernel:" + _reason(str(e)))
                continue
            finally:
                if timing:
                    sec["trunk"] += (perf_counter() - t0) - (sec["mask"] - mask_before)
            if not choices:
                dead(tokens, "mask:no_legal_token")
                continue
            if use_value:
                children.extend(score_children(rank, tokens, logp, cache, s, open_state, batch, choices, trunk,
                                               width_limit))
            else:
                for child_rank, (rows, lp) in enumerate(choices):
                    children.append((logp + float(lp), rank, child_rank, rows, width_limit))

        next_live = []
        if use_value:
            for score, _, _, child_logp, v, child_tokens, program, child_cache, child_s, child_open_state in \
                    sorted(children, key=lambda x: (-x[0], x[1], x[2])):
                if program is not None:
                    result.finished.append((score, child_logp, v, child_tokens, program))
                else:
                    next_live.append((child_logp, child_tokens, child_cache, child_s, child_open_state))
                    stats["max_live"] = max(stats["max_live"], len(next_live))
                    if len(next_live) == B:
                        break
        else:
            # Parent prefixes are distinct and equally long. Only siblings can yield identical token lists.
            seen = [[] for _ in live]
            for lp, rank, _, rows, width_limit in sorted(children, key=lambda x: (-x[0], x[1], x[2])):
                _, parent, p_cache, _, _ = live[rank]
                built = expand_child(seen[rank], parent, p_cache, rows, width_limit)
                if built is None:
                    continue
                child_tokens, program, child_cache, child_s = built
                if program is not None:
                    result.finished.append((lp, child_tokens, program))
                else:
                    next_live.append((lp, child_tokens, child_cache, child_s, None))
                    stats["max_live"] = max(stats["max_live"], len(next_live))
                    if len(next_live) == B:
                        break
        live = next_live
        result.finished.sort(key=lambda x: -x[0])
        del result.finished[B:]
        # Log-probabilities can only fall and clipped V <= 1, so any descendant scores at most logp + value_weight.
        if live and len(result.finished) == B:
            best_bound = (max(x[0] for x in live) + value_weight) if use_value else live[0][0]
            if best_bound <= result.finished[-1][0]:
                break
    if result.finished:
        result.tokens, result.reason = [], None
    return result
