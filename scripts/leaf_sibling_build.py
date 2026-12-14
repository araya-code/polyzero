"""D50 protocol amendment: the leaf's build miss under step 8's real sibling pattern (child = parent + one codec token).

For each model, its own actions_v1 token stream is cut at EVERY position t; the parent is tokens[:t]; 16 children =
the real next token + 15 alternatives drawn by a fixed rule (seed = position) from the token kinds the grammar allows
there, each field resampled uniformly over its classes (categorical shapes from the model's own tokens); fewer if fewer
are distinct. Positions are walked in order (the real child at t is the parent at t+1); one cache per program, no
pre-warming. A prefix is valued as step 8 would: a part still open (no POSE yet) sits at the world origin (POSE 0; the
pose is outside the cache key either way); a PART with no PRIM yet adds no geometry. Kernel/IR errors are paid misses.

--rule empirical (D50 amendment 2, default): fields from the pilot corpus histogram instead (sha-checked).

Two passes per model over the same children: old BuildCache vs BuildCache(prefix=True); every child's outcome must
be byte-identical (else exit 1). Reports ms per child by position class, prefix reuse, part-cache hits, peak RAM.
"""
import argparse
import copy
import hashlib
import importlib
import json
import random
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.ir.schema import IRError, Program, to_dict  # noqa: E402
from polyzero.kernel import build  # noqa: E402
from polyzero.kernel.build import BuildCache  # noqa: E402
from polyzero.kernel.mesh import KernelError  # noqa: E402
from polyzero.kernel import prims  # noqa: E402
from polyzero.kernel.width_fit import op_wmax  # noqa: E402
from polyzero.model import width_mask as WM  # noqa: E402
from polyzero.model.actions import DEFAULTS, Q, decode, encode  # noqa: E402

AFTER = {"BEGIN": ["PART"], "POSE": ["PART", "END"], "PART": ["PRIM"], "PRIM": ["PRE", "OP", "ARRAY", "MIRROR_OP", "POSE"],
         "PRE": ["OP", "ARRAY", "MIRROR_OP", "POSE"], "OP": ["OP", "ARRAY", "MIRROR_OP", "POSE"],
         "ARRAY": ["OP", "ARRAY", "MIRROR_OP", "POSE"], "MIRROR_OP": ["OP", "ARRAY", "MIRROR_OP", "POSE"]}
ROT = round(360 / DEFAULTS["rotate_step_deg"])


def classify(kind):
    return {"PART": "new_part", "PRIM": "new_part", "END": "end", "POSE": "pose"}.get(kind, "next_op")


def resample(tok, rng, n_parts, palette):
    """Same shape, every binned/class field uniform over its classes (residual 0)."""
    t = copy.deepcopy(tok)
    for k, v in list(t.items()):
        if k == "size":
            t[k] = [(rng.randrange(DEFAULTS["size_bins"]), 0.0) for _ in v]
        elif k in ("translate", "offset"):
            t[k] = [(rng.randrange(DEFAULTS["translate_bins"]), 0.0) for _ in v]
        elif k == "rotate":
            t[k] = [(rng.randrange(ROT), 0.0) for _ in v]
        elif isinstance(v, dict) and "bin" in v:
            t[k] = {"sign": 1, "bin": (rng.randrange(DEFAULTS["length_bins"]), 0.0)}
        elif k in ("factor", "position"):
            t[k] = (rng.randrange(DEFAULTS["unit_bins"]), 0.0)
        elif k == "parent":
            t[k] = rng.choice([None] + list(range(n_parts))) if n_parts else None
        elif k == "colour":
            t[k] = rng.randrange(max(1, len(palette)))
        elif k == "mirror" and tok["t"] == "PART":
            t[k] = rng.choice(["none", "x", "y"])
    return t


BINS = {"size": DEFAULTS["size_bins"], "translate": DEFAULTS["translate_bins"], "offset": DEFAULTS["translate_bins"],
        "rotate": ROT, "len": DEFAULTS["length_bins"], "unit": DEFAULTS["unit_bins"]}


def _draw(counts, classes, rng):
    """Add-one over the legal classes, then a draw proportional to count + 1."""
    w = [counts.get(c, 0) + 1 for c in classes]
    return rng.choices(classes, weights=w)[0]


class Empirical:
    """D50 amendment 2: fields from the pilot corpus distribution (scripts/token_field_hist.py), conditioned on
    token type + op kind; add-one over legal classes; legal shapes = corpus shapes + the models' own shapes."""

    def __init__(self, hist, shapes):
        self.h = hist
        types = set(hist["shape"]) | set(shapes)
        self.shapes = {t: sorted(set(hist["shape"].get(t, {})) | {_shape_of(x) for x in shapes.get(t, [])}) for t in types}

    def token(self, kind, rng, n_parts, palette, mask=None):
        """mask (D52 O1, --mask only): callable(shape) -> None (no width field / no mask) or (legal bins, cap fn) for
        the shape's width field; a shape with no legal bin is redrawn (masked upstream). mask=None: the frozen
        D50 (b) rule, same draws as before."""
        if kind == "END":
            return {"t": "END"}
        if mask is None:
            return self._token(kind, rng, n_parts, palette)
        for _ in range(50):
            tok = self._token(kind, rng, n_parts, palette, mask)
            if tok is not None:
                return tok
        return None

    def _token(self, kind, rng, n_parts, palette, mask=None):
        for _ in range(50):
            shape = json.loads(_draw(self.h["shape"].get(kind, {}), self.shapes[kind], rng))
            if kind != "PART" or shape.get("parent") is None or shape["parent"] < n_parts:
                break
        else:
            shape["parent"] = None
        if kind == "PART":
            shape["colour"] = min(shape.get("colour", 0), max(0, len(palette) - 1))
        sub = shape.get("kind") or shape.get("mode") or shape.get("type") or ""
        legal = mask(shape) if mask is not None else None
        if legal is not None and not any(legal[0]):
            return None  # no legal width for this (kind, selection) here: masked upstream, redraw
        tok = {"t": kind}
        for f, v in shape.items():
            cnt = self.h["bins"].get(f"{kind}/{sub}.{f}", {})
            if f in ("size", "translate", "offset", "rotate"):
                tok[f] = [(int(_draw(cnt, [str(c) for c in range(BINS[f])], rng)), 0.0) for _ in range(v)]
            elif v == "len" and legal is not None and f == WIDTH_FIELD.get(sub):
                k = int(_draw(cnt, [str(c) for c in range(BINS["len"]) if legal[0][c]], rng))
                tok[f] = {"sign": 1, "bin": (k, legal[1](k))}
            elif v == "len":
                tok[f] = {"sign": 1, "bin": (int(_draw(cnt, [str(c) for c in range(BINS["len"])], rng)), 0.0)}
            elif v == "unit":
                tok[f] = (int(_draw(cnt, [str(c) for c in range(BINS["unit"])], rng)), 0.0)
            else:
                tok[f] = v
        return tok

    def kind(self, prev, rng):
        return _draw(self.h["next"].get(prev, {}), AFTER[prev], rng)


def _shape_of(tok):
    shape = {}
    for k, v in tok.items():
        if k in ("size", "translate", "offset", "rotate"):
            shape[k] = len(v)
        elif isinstance(v, dict) and "bin" in v:
            shape[k] = "len"
        elif k in ("factor", "position"):
            shape[k] = "unit"
        elif k in ("D", "palette", "budget"):
            continue
        else:
            shape[k] = v
    return json.dumps(shape, sort_keys=True)


WIDTH_FIELD = {"inset": "width", "bevel": "width", "extrude": "inset"}


class Masker:
    """D52 O1 decoder mask for the harness (--mask): w_max of (the open part's mesh before the new op, kind, selector)
    via kernel.width_fit.op_wmax, legal bins via model.width_mask (rule B) and the residual cap. Cached per
    (position, faces|edges, selector) (inset and extrude-inset share the face prep). Times op_wmax (mask_ms; the
    parent mesh comes from the build prefix cache in a real search: its replay here is timed apart, mesh_ms)."""

    def __init__(self, cfg, arm=None):
        self.cfg, self.arm = cfg, arm  # arm (D52 O2): also run arm.wmax on every miss, timed apart, held equal
        self.arm_ms, self.arm_diff, self.arm_unhandled = 0.0, [], 0
        self.mask_ms = self.mesh_ms = 0.0
        self.hits = self.misses = self.illegal = self.parent_fail = 0
        self.cache, self.mesh_at = {}, {}

    def at(self, tokens, t, q):
        self.tokens, self.t, self.q = tokens, t, q

    def _mesh(self):
        if self.t in self.mesh_at:
            return self.mesh_at[self.t]
        t0 = time.perf_counter()
        probe = {"t": "OP", "kind": "taper", "axis": "z", "factor": (16, 0.0)}
        mesh = None
        try:
            prog = decode(complete(self.tokens[:self.t] + [probe], self.q), self.cfg)
            part = prog.parts[-1]
            last = max(i for i, op in enumerate(part.ops) if op.kind != "xform")
            mesh, _ = _build_mod._local(part, self.cfg, ops=part.ops[:last], native=self.arm)  # same bytes
        except (KernelError, IRError):  # the parent does not build: no mask (the child is a paid miss anyway)
            mesh = None
            self.parent_fail += 1
        self.mesh_ms += (time.perf_counter() - t0) * 1e3
        self.mesh_at = {self.t: mesh}
        return mesh

    def __call__(self, shape):
        sub = shape.get("kind")
        if self.tokens[self.t - 1]["t"] == "BEGIN" or sub not in WIDTH_FIELD or shape.get(WIDTH_FIELD[sub]) != "len":
            return None
        sel = shape["edges"] if sub == "bevel" else shape["faces"]
        key = (self.t, "edges" if sub == "bevel" else "faces", sel)
        hit = self.cache.get(key)
        if hit is None:
            self.misses += 1
            mesh = self._mesh()
            if mesh is None:
                return None
            d = self.q.d
            t0 = time.perf_counter()
            wmax, _ = op_wmax(mesh, sub, sel, self.cfg, WM.top_width(d), WM.edges(d))
            legal = WM.legal_bins(d, wmax)
            self.mask_ms += (time.perf_counter() - t0) * 1e3
            if self.arm is not None:
                t0 = time.perf_counter()
                handled, aw = self.arm.wmax(mesh, sub, sel, WM.top_width(d), WM.edges(d))
                legal_a = WM.legal_bins(d, aw) if handled else None
                self.arm_ms += (time.perf_counter() - t0) * 1e3
                if not handled:
                    self.arm_unhandled += 1
                elif not (aw == wmax or (aw is not None and wmax is not None and aw != aw and wmax != wmax)) \
                        or list(legal_a) != list(legal):
                    self.arm_diff.append([self.t, sub, sel, wmax, aw])
            cap = WM.floor4(wmax) if wmax is not None else 0.0

            def res(k, d=d, wmax=wmax, cap=cap):
                return 0.0 if WM.decode_width(d, k, 0.0) <= cap else WM.max_residual(d, k, wmax)
            hit = (legal, res)
            self.cache[key] = hit
        else:
            self.hits += 1
        if not any(hit[0]):
            self.illegal += 1
        return hit


def alternatives(tokens, t, shapes, rng, emp=None, mask=None):
    real = tokens[t]
    prev = tokens[t - 1]["t"]
    n_parts = sum(1 for x in tokens[:t] if x["t"] == "PART")
    out, seen = [real], {json.dumps(real, sort_keys=True)}
    kinds = AFTER[prev]
    tries = 0
    while len(out) < 16 and tries < 400:
        tries += 1
        if emp is not None:
            cand = emp.token(emp.kind(prev, rng), rng, n_parts, tokens[0]["palette"], mask)
            if cand is None:
                continue
            key = json.dumps(cand, sort_keys=True)
            if key not in seen:
                seen.add(key)
                out.append(cand)
            continue
        kind = rng.choice(kinds)
        if kind == "END":
            cand = {"t": "END"}
        else:
            pool = shapes.get(kind)
            if not pool:
                continue
            cand = resample(rng.choice(pool), rng, n_parts, tokens[0]["palette"])
        key = json.dumps(cand, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(cand)
    return out


def complete(prefix, q):
    """The program step 8 values for a token prefix (see module doc)."""
    toks = list(prefix)
    if toks[-1]["t"] == "END":
        return toks
    if toks[-1]["t"] == "PART":
        toks = toks[:-1]
    if toks[-1]["t"] not in ("BEGIN", "POSE"):  # a part is open: put it at its parent's frame (world = parent frame)
        toks.append({"t": "POSE", "translate": q.vlin([0.0, 0.0, 0.0]), "rotate": [q.rot(0.0)] * 3})
    return toks + [{"t": "END"}]


def program_of(toks, cfg):
    if len(toks) == 2:
        return None
    try:
        return decode(toks, cfg)
    except Exception as e:  # an alternative the grammar shape allows but decode rejects: a paid miss with no build
        return e


def outcome(prog, cfg, cache, native=None):
    if prog is None:
        return ("empty",)
    if isinstance(prog, Exception):
        return ("decode_error", type(prog).__name__)
    try:
        parts = build(prog, cfg, cache, native=native)
    except (KernelError, IRError) as e:
        return ("error", type(e).__name__, getattr(e, "code", str(e)), getattr(e, "part", None), getattr(e, "op_index", None))
    return tuple((p.name, p.key, p.mesh.verts.tobytes(), tuple(p.mesh.faces), p.frame.tobytes(),
                  None if p.place is None else p.place.tobytes()) for p in parts)


_build_mod = importlib.import_module("polyzero.kernel.build")
_CLAMPS = [0]
_orig_clamped = _build_mod._clamped


def _counted(run_, width, cfg_, mesh):
    _CLAMPS[0] += 1
    return _orig_clamped(run_, width, cfg_, mesh)


_build_mod._clamped = _counted


class _Repairs:
    """Observe-only counter (kernel.build._observer): TRUE D22 repairs (too-wide clamps, empty-selection no-ops) in
    the ops a child actually runs (cache hits run nothing). The _CLAMPS counter above counts every _clamped CALL, i.e.
    every inset / bevel / extrude-inset op built, too wide or not (D50's "clamped_children" measured that)."""

    def __init__(self):
        self.clamps = self.noops = 0
        self.where, self.examples = None, []

    def at(self, part, index, op):
        self.where = (part, index, op)

    def clamp(self, asked, use):
        self.clamps += 1
        if len(self.examples) < 40 and self.where is not None:
            part, index, op = self.where
            self.examples.append({"part": part, "op_index": index, "kind": op.kind, "asked": asked, "use": use,
                                  "params": {k: v for k, v in op.params.items() if not hasattr(v, "shape")}})

    def noop(self):
        self.noops += 1


def make_arm(kind, cfg):
    """D52 O2: a fresh kernel arm (its counts cover one run), or None for the Python path."""
    if kind in (None, "off"):
        return None
    if kind == "rust":
        from polyzero import native
        return native.Arm(cfg)
    from polyzero.kernel import scalar_arm
    return scalar_arm.Arm(cfg)


def run(name, cfg, prefix, children_of, arm=None):
    cache = BuildCache(cfg, prefix=prefix)
    cache.native = arm
    clamp = {"children": 0, "ms": 0.0}
    hits = {"part_hit": 0, "part_miss": 0}
    orig_get = cache.get

    def get(key):
        h = orig_get(key)
        hits["part_hit" if h is not None else "part_miss"] += 1
        return h
    cache.get = get
    ms, outs = defaultdict(list), []
    reuse = defaultdict(lambda: [0, 0])
    rep = _Repairs()
    true = {"children": 0, "ms": 0.0, "noop_children": 0}
    _build_mod._observer = rep
    for cls, progs in children_of:
        for prog in progs:
            r0 = (cache.prefix.reused, cache.prefix.replayed) if prefix else (0, 0)
            c0 = _CLAMPS[0]
            k0, n0 = rep.clamps, rep.noops
            t0 = time.perf_counter()
            out = outcome(prog, cfg, cache)
            dt = (time.perf_counter() - t0) * 1e3
            ms[cls].append(dt)
            if _CLAMPS[0] > c0:
                clamp["children"] += 1
                clamp["ms"] += dt
            if rep.clamps > k0:
                true["children"] += 1
                true["ms"] += dt
            true["noop_children"] += rep.noops > n0
            outs.append(out)
            if prefix:
                reuse[cls][0] += cache.prefix.reused - r0[0]
                reuse[cls][1] += cache.prefix.replayed - r0[1]
    _build_mod._observer = None
    hits["clamped_children"] = clamp["children"]   # = children that built a width op (see _Repairs)
    hits["clamp_mean_ms"] = round(clamp["ms"] / max(1, clamp["children"]), 2)
    hits["true_clamp_children"] = true["children"]
    hits["true_clamp_mean_ms"] = round(true["ms"] / max(1, true["children"]), 2)
    hits["empty_noop_children"] = true["noop_children"]
    hits["true_clamp_examples"] = rep.examples
    return ms, outs, hits, dict(reuse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["well", "watchtower"])
    ap.add_argument("--out", default="out/m2/leaf_sibling_build.json")
    ap.add_argument("--rule", choices=["uniform", "empirical"], default="empirical")
    ap.add_argument("--hist", default="docs/m2/stop_c/token_field_hist.json")
    ap.add_argument("--hist-sha", default="d3e64fd39dd05b89425c96bd24acc786462a65c8304689d5b022def9e44deb29")
    ap.add_argument("--mask", action="store_true",
                    help="D52 O1 re-measure: the decoder's width-fit mask (model.width_mask rule B) on the width "
                         "fields of rule-empirical alternatives; children de-duplicated by decoded program; mask ms "
                         "per child reported (mask_ms_per_child, added to the leaf by nano_spike_v1 --leaf-build)")
    ap.add_argument("--native", choices=["off", "rust", "scalar"], default="off",
                    help="D52 O2: also build every child through this kernel arm (prefix cache): its ms/child is "
                         "the O2 unit (arm_ms_per_child); every outcome must equal the Python one (arm_not_identical)")
    a = ap.parse_args()
    if a.mask and a.rule != "empirical":
        sys.exit("--mask needs --rule empirical (the pre-registered re-measure rule)")
    cfg = load_config()
    streams = {m: encode(ir.load(ROOT / "examples" / f"{m}.yaml"), cfg) for m in a.models}
    shapes = defaultdict(list)
    for toks in streams.values():
        for x in toks:
            if x["t"] not in ("BEGIN", "END"):
                shapes[x["t"]].append(x)
    emp = None
    if a.rule == "empirical":
        raw = (ROOT / a.hist).read_bytes()
        if hashlib.sha256(raw).hexdigest() != a.hist_sha:
            sys.exit(f"{a.hist}: sha differs from the pre-registered {a.hist_sha}")
        emp = Empirical(json.loads(raw), shapes)
    report, bad = {"rule": a.rule, "hist_sha": a.hist_sha if emp else None, "mask": a.mask, "native": a.native}, 0
    if a.native != "off":
        from polyzero import native as _nat
        report["provenance"] = _nat.provenance()
        if a.native == "scalar":  # R11 for the control arm (advisor 15 Dec, Q3 (iv))
            from polyzero.kernel import scalar_arm as _sca
            report["provenance"].update(_sca.provenance())
    for m, toks in streams.items():
        q = Q(toks[0]["D"])
        children_of = []
        masker = Masker(cfg, make_arm(a.native, cfg)) if a.mask else None
        dupes = 0
        for t in range(1, len(toks)):
            rng = random.Random(t)
            if masker is not None:
                masker.at(toks, t, q)
            kids = alternatives(toks, t, shapes, rng, emp, masker)
            progs = [program_of(complete(toks[:t] + [k], q), cfg) for k in kids]
            if masker is not None:  # every residual above the cap decodes to one width: keep one child per program
                seen, kept = set(), []
                for prog in progs:
                    key = repr(to_dict(prog)) if isinstance(prog, Program) else repr(prog)
                    if key in seen:
                        dupes += 1
                        continue
                    seen.add(key)
                    kept.append(prog)
                progs = kept
            children_of.append((classify(toks[t]["t"]), progs))
        old_ms, old_out, old_hits, _ = run(m, cfg, False, children_of)
        new_ms, new_out, new_hits, reuse = run(m, cfg, True, children_of)
        diff = sum(1 for x, y in zip(old_out, new_out) if x != y)
        bad += diff
        arm_row = None
        if a.native != "off":
            arm = make_arm(a.native, cfg)
            arm_ms, arm_out, arm_hits, _ = run(m, cfg, True, children_of, arm)
            arm_diff = sum(1 for x, y in zip(new_out, arm_out) if x != y)
            bad += arm_diff
            alla = [v for x in arm_ms.values() for v in x]
            arm_row = {"arm": a.native, "arm_not_identical": arm_diff, "arm_ms_per_child": round(sum(alla) / len(alla), 3),
                       "arm_classes_ms": {c: round(sum(v) / len(v), 3) for c, v in sorted(arm_ms.items())},
                       "arm_counts": dict(sorted(arm.counts.items())), "arm_part_cache": arm_hits}
        row = {"tokens": len(toks), "children": len(old_out), "not_identical": diff,
               "errors": sum(1 for o in old_out if o and o[0] in ("error", "decode_error")),
               "old_part_cache": old_hits, "new_part_cache": new_hits, "classes": {}}
        for cls in sorted(old_ms):
            o, n = old_ms[cls], new_ms[cls]
            row["classes"][cls] = {"children": len(o), "old_ms": round(sum(o) / len(o), 3), "new_ms": round(sum(n) / len(n), 3),
                                   "ops_reused": reuse.get(cls, [0, 0])[0], "ops_replayed": reuse.get(cls, [0, 0])[1]}
        allo = [v for x in old_ms.values() for v in x]
        alln = [v for x in new_ms.values() for v in x]
        row["old_ms_per_child"] = round(sum(allo) / len(allo), 3)
        row["new_ms_per_child"] = round(sum(alln) / len(alln), 3)
        if masker is not None:
            row["mask"] = {"mask_ms_total": round(masker.mask_ms, 2), "mask_ms_per_child": round(masker.mask_ms / len(alln), 4),
                           "mesh_ms_total_excluded": round(masker.mesh_ms, 2), "wmax_cache_hits": masker.hits,
                           "wmax_cache_misses": masker.misses, "no_legal_bin_redraws": masker.illegal,
                           "parent_build_failures": masker.parent_fail,
                           "duplicate_children_dropped": dupes}
            if masker.arm is not None:
                bad += len(masker.arm_diff)
                row["mask"].update({"arm_mask_ms_total": round(masker.arm_ms, 2),
                                    "arm_mask_ms_per_child": round(masker.arm_ms / len(alln), 4),
                                    "arm_wmax_not_identical": len(masker.arm_diff), "arm_wmax_diff": masker.arm_diff[:5],
                                    "arm_wmax_unhandled": masker.arm_unhandled,
                                    "arm_mask_counts": dict(sorted(masker.arm.counts.items()))})
        if arm_row is not None:
            row["arm"] = arm_row
        report[m] = row
        print(m, json.dumps(row), flush=True)
    report["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1))
    print("peak_rss_mb", report["peak_rss_mb"], "not_identical", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
