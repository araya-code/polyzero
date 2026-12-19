"""Step-7 value labels (advisor review 15 Dec, Q3): one-token perturbations of the expert program, labelled by the
judge v1 shape term (no gates) of the full perturbed program vs the target, numpy reference kernel + judge (R4).

Per program (seen train rows only; never h1/h2), 8 positions drawn with a fixed seed (sha256 of the program name):
  - 2 siblings of the same token type (and op kind / array mode / prim type), drawn by the frozen STOP C empirical
    rule (leaf_sibling_build.Empirical, docs/m2/stop_c/token_field_hist.json, sha-checked) in the STOP C codec's
    token space; the sibling replaces the expert token, the expert suffix is kept;
  - structural siblings where the grammar allows them: early POSE (the open part closes with its own expert POSE,
    its remaining body tokens dropped) and early END (the program stops here).
Each perturbed program is decoded, then re-encoded and decoded with the step-7 field-table codec: the label is on what
is built (R13). A showable child whose suffix fails has label 0. Illegal or unshowable children have no sibling
token and are counted. The expert child is 1.0 by construction (not stored).
Rows: {name, t, class (same_op|next_op|new_part|pose|end, by the expert token at t), sibling, kind, label, error}.
"""
import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

HIST = "docs/m2/stop_c/token_field_hist.json"
HIST_SHA = "d3e64fd39dd05b89425c96bd24acc786462a65c8304689d5b022def9e44deb29"
POSITIONS, SIBLINGS = 8, 2


def classify(tokens, t):
    typ = tokens[t]["t"]
    if typ == "END":
        return "end"
    if typ == "POSE":
        return "pose"
    if typ == "PART":
        return "new_part"
    prev = tokens[t - 1]["t"]
    return "next_op" if prev in ("PRIM", "PRE", "OP", "ARRAY", "MIRROR_OP") else "same_op"


def _sub(tok):
    return tok.get("kind") or tok.get("mode") or tok.get("type")


def _same_siblings(tokens, t, emp, rng, cfg):
    """Draw unique old-codec siblings, with the original RNG state at the next position."""
    from polyzero.model.actions import Q
    q, top = Q(tokens[0]["D"]), cfg["limits"]["torus_thickness"][1]
    real = tokens[t]
    if real["t"] in ("BEGIN", "END"):
        return
    seen = {json.dumps(real, sort_keys=True)}
    n_parts = sum(x["t"] == "PART" for x in tokens[:t])
    for _ in range(200):
        cand = emp.token(real["t"], rng, n_parts, tokens[0]["palette"])
        if cand is None or _sub(cand) != _sub(real):
            continue
        if real["t"] == "PART":
            cand = {**cand, "role": real["role"]}
        if isinstance(cand.get("thickness"), float):  # the frozen histogram has it raw; the codec bins it now
            cand["thickness"] = (q.unit(cand["thickness"], top)[0], 0.0)
        key = json.dumps(cand, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        if len(seen) == SIBLINGS + 1:
            # Extra tries can replace illegal draws without changing the draws at subsequent positions.
            retries = random.Random(0)
            retries.setstate(rng.getstate())
            rng = retries
        yield tokens[:t] + [cand] + tokens[t + 1:]


def _structural_siblings(tokens, t):
    real = tokens[t]
    open_part = real["t"] in ("OP", "ARRAY", "MIRROR_OP", "PRE") and any(x["t"] == "PART" for x in tokens[:t])
    if open_part:  # early POSE: close the open part with its own POSE now
        end = next(j for j in range(t, len(tokens)) if tokens[j]["t"] == "POSE")
        if end > t:
            yield "early_pose", end
    if real["t"] in ("PART", "OP", "ARRAY", "MIRROR_OP") and t > 1 and tokens[t - 1]["t"] == "POSE":
        yield "early_end", None


def _convert(toks, i, table, cfg, c, *, from_end=None, op_prefix=None):
    from polyzero.model import actions as A

    pert = A.decode(toks, cfg)
    converted = A.encode(pert, cfg, c=c, d=table[0]["D"], order=[p.name for p in pert.parts], op_prefix=op_prefix)
    expected = table[i]
    j = i if from_end is None else len(converted) - from_end
    if not 0 <= j < len(converted) or (converted[j]["t"], _sub(converted[j])) != (expected["t"], _sub(expected)):
        raise ValueError("converted sibling moved or changed variant")
    sibling = converted[j]
    if sibling["t"] == "PART":
        sibling["role"] = expected["role"]
    return sibling


def _convert_child(toks, i, table, cfg, c, *, op_prefix=None):
    """Close the old-codec prefix using only the tokens needed to encode the child."""
    from polyzero.kernel.mesh import KernelError
    from polyzero.kernel.ops import rotation
    from polyzero.model import actions as A
    from polyzero.model.normal_form import euler

    prefix = toks[:i + 1]
    j = next(j for j in range(i, len(toks)) if toks[j]["t"] == "POSE")
    if j != i:
        start = max(k for k, tok in enumerate(prefix) if tok["t"] == "PART")
        if start == i:
            prefix.append(toks[i + 1])  # PART needs a PRIM before a POSE.
        body = {tok["t"] for tok in prefix[start + 1:]}
        copies = {"ARRAY", "MIRROR_OP"}
        if "PRE" in body and not body & copies:
            prefix.append(next(tok for tok in toks[i + 1:j] if tok["t"] in copies))
        prefix.append(toks[j])
    end = [{"t": "END"}]
    try:
        return _convert(prefix + end, i, table, cfg, c, from_end=len(prefix) + 1 - i, op_prefix=op_prefix)
    except (ValueError, ArithmeticError, KernelError):
        if toks[i]["t"] != "PRE":
            raise
    # A shorter suffix may allow normal form to fold PRE into POSE. The open child still has the PRE.
    old_q, q = A.Q(toks[0]["D"]), A.Q(table[0]["D"], c)
    pose = toks[i]
    x = A._xop(old_q.vunlin(pose["translate"], True), [old_q.unrot(k, r) for k, r in pose["rotate"]])
    if x is None:
        return {"t": "PRE", "translate": q.vlin([0.0] * 3), "rotate": [q.rot(0.0)] * 3}
    angles = euler(rotation(x.params["rotate"]))
    return {"t": "PRE", "translate": q.vlin(x.params["translate"]), "rotate": [q.rot(round(a, 4)) for a in angles]}


def _legal_sibling(prefix, sib, cfg, t, mask, width_limit, *, raw=False):
    from polyzero.model import fields as F, legality as L, width_mask as W

    if sib["t"] not in F.TYPES or not mask(None, "token", [])[F.TYPES.index(sib["t"])]:
        return False
    try:
        rows = [(f, k, r) for j, f, k, r in F.flatten(prefix + [sib], cfg) if j == len(prefix)]
    except (KeyError, ValueError):
        return False
    typ = sib["t"]
    for j, (f, k, _) in enumerate(rows[1:], 1):
        base = f.split(".")[0].split("[")[0]
        if raw and t["tokens"][typ]["fields"][base]["head"] == "bins":
            continue  # The raw candidate's bins belong to the STOP C codec.
        m = mask(typ, f, rows[:j])
        if m is None:
            m = L.field_mask(prefix, typ, f, t)
        if f == "parent":  # The search pointer head puts the root first.
            k = 0 if k == t["parts_max"] else k + 1
        if not 0 <= k < len(m) or not m[k]:
            return False
    kind = sib.get("kind")
    field = "inset" if kind == "extrude" else "width"
    if not raw and typ == "OP" and (typ, kind, field) in L.WIDTH_FIELDS and sib[field] is not None:
        d, c = prefix[0]["D"], F.codec_options(t)
        wmax = width_limit(kind, sib["edges" if kind == "bevel" else "faces"])
        return wmax is not None and W.decode_width(d, *sib[field]["bin"], c=c) <= W.floor4(wmax)
    return True


def _target_distances(sil, distance):
    """The Judge computes each orbit view independently on the same grid."""
    first, unique, inverse = {}, [], []
    for i, view in enumerate(sil.cpu().numpy()):
        slot = first.setdefault(view.tobytes(), len(unique))
        if slot == len(unique):
            unique.append(i)
        inverse.append(slot)
    return distance(sil) if len(unique) == len(inverse) else distance(sil[unique])[inverse]


def _cached_mask(mask, prefix, tt):
    from polyzero.model import legality as L

    masks = {}

    def get(typ, field, rows):
        key = typ, field, tuple(rows)
        if key not in masks:
            result = mask(typ, field, rows)
            masks[key] = L.field_mask(prefix, typ, field, tt) if result is None else result
        return masks[key]

    return get


def _shape_key(parts):
    # Triangle order and exact vertices determine the Judge's depth, normals and silhouettes.
    return tuple((part.mesh.verts.tobytes(), tuple(part.mesh.faces)) for part in parts)


def label_program(name, prog, cfg, emp, c, *, reuse=True, same_siblings=2, roles=None):
    """Convert STOP C siblings to the expert's table codec, then label the resulting program."""
    from polyzero.judge.soft import Target, score
    from polyzero.kernel import build
    from polyzero.kernel.build import BuildCache
    from polyzero.model import actions as A, fields as F
    from polyzero.model.decode_v1 import TargetInfo, mask_fn_for, prefix_inputs, width_limits_for
    from polyzero.model.samples import expert_tokens
    from polyzero.model.value_data import child_inputs

    class LabelTarget(Target):
        def _distance(self, sil):
            return _target_distances(sil, super()._distance)

    op_prefix = BuildCache(cfg, prefix=True).prefix if reuse else None
    tokens = A.encode(prog, cfg, op_prefix=op_prefix, roles=roles)  # the STOP C codec space of the frozen rule
    table, expert = expert_tokens(prog, cfg, c, op_prefix=op_prefix, roles=roles)
    built = build(expert, cfg, prefix=op_prefix)
    target = (LabelTarget if reuse else Target)(built, expert, cfg)
    shapes = {}
    tt = F.table()
    tgt = TargetInfo.from_built(table[0], built, cfg)
    cache = {}
    struct = [x["t"] for x in tokens] == [x["t"] for x in table]
    rng = random.Random(int(hashlib.sha256(name.encode()).hexdigest()[:16], 16))
    cand = list(range(1, len(tokens) - 1))
    positions = sorted(rng.sample(cand, min(POSITIONS, len(cand))))
    rows = []
    for t in positions:
        cls = classify(tokens, t)
        prefix = table[:t]
        if struct:
            state = prefix_inputs(prefix, tgt, cfg, tt, cache)
            limit = width_limits_for(prefix, state, cfg, tt)
            mask = mask_fn_for(prefix, state, cfg, tt, tt["parts_max"], width_limit=limit)
            if reuse:
                mask = _cached_mask(mask, prefix, tt)

        def check_child(kind, sib, suffix, old_tokens=None, *, score_child=True):
            row = {"name": name, "t": t, "class": cls, "kind": kind, "label": 0.0, "sibling": None}
            if not struct:
                return dict(row, error="convert")
            error = None
            if old_tokens is not None:
                try:
                    if not _legal_sibling(prefix, sib, cfg, tt, mask, limit, raw=True):
                        return dict(row, error="illegal")
                    sib = _convert(old_tokens, t, table, cfg, c, op_prefix=op_prefix)
                except Exception as e:
                    error = type(e).__name__
                    try:
                        sib = _convert_child(old_tokens, t, table, cfg, c, op_prefix=op_prefix)
                    except Exception:
                        return dict(row, error="unshowable")
            try:
                if not _legal_sibling(prefix, sib, cfg, tt, mask, limit):
                    return dict(row, error="illegal")
            except Exception as e:  # An unbuildable prefix has no width mask.
                return dict(row, error=type(e).__name__)
            if not score_child:
                return dict(row, error=None)
            if error is None:
                try:
                    built_p = A.decode(prefix + [sib] + suffix, cfg, c=c)
                    parts = build(built_p, cfg, prefix=op_prefix)
                    key = _shape_key(parts) if reuse else None
                    if key in shapes:
                        label = shapes[key]
                    else:
                        label = round(float(score(parts, built_p, target, cfg, gates="none")["shape"]), 6)
                        if reuse:
                            shapes[key] = label
                    return dict(row, label=label, sibling=sib, error=None)
                except Exception as e:  # A full-program failure may still have a showable child.
                    error = type(e).__name__
            try:
                if child_inputs(table, t, sib, tgt, cfg, tt, cache)["open"][49]:
                    return dict(row, error="unshowable")
            except Exception:  # The child's committed prefix cannot be built.
                return dict(row, error="unshowable")
            return dict(row, sibling=sib, error=error)

        kept = 0
        for toks in _same_siblings(tokens, t, emp, rng, cfg):
            row = check_child("same", toks[t], table[t + 1:], old_tokens=toks,
                              score_child=kept < same_siblings)
            if kept < same_siblings or row["error"] == "illegal":
                rows.append(row)
            kept += row["error"] != "illegal"
            if kept == SIBLINGS:
                break
        for kind, end in _structural_siblings(tokens, t):
            if end is None:
                rows.append(check_child(kind, {"t": "END"}, []))
            else:
                rows.append(check_child(kind, table[end] if struct else tokens[end], table[end + 1:]))
    return rows


_W = {}


def _init(reuse=True, same_siblings=2):
    import torch
    torch.set_num_threads(1)
    from leaf_sibling_build import Empirical
    from polyzero.config import load_config
    from polyzero.model import fields as F
    _W.update(cfg=load_config(), c=F.codec_options(F.table()), reuse=reuse, same_siblings=same_siblings,
              emp=Empirical(json.loads((ROOT / HIST).read_bytes()), {}))


def _one(row):
    import time
    from polyzero import ir
    from polyzero.kernel import width_nf
    from polyzero.model.roles import part_roles, regenerate
    t0 = time.process_time()
    rid = f"{row['kind']}/{row['budget']}/{row['preset']}/{row['seed']}"
    cfg = _W["cfg"]
    try:
        prog, blueprint = regenerate(row["kind"], row["budget"], row["preset"], row["seed"], cfg)
        nf, _, _ = width_nf.normalise(prog, cfg, check=False)
        if ir.canonical_hash(nf, cfg) != row["hash"]:
            return rid, None, "hash_mismatch", time.process_time() - t0
        rows = label_program(rid, nf, cfg, _W["emp"], _W["c"], reuse=_W["reuse"], same_siblings=_W["same_siblings"],
                             roles=part_roles(nf, blueprint))
    except Exception as e:  # noqa: BLE001 - counted
        return rid, None, f"error:{type(e).__name__}", time.process_time() - t0
    for r in rows:
        r["split"] = row["split"]
    return rid, rows, None, time.process_time() - t0


def dataset_main(a):
    """Dataset mode (Q3 at scale): train + val_a rows only (test, val_b, held_out refused: R7), a pool of workers,
    rows in input order; OUT and OUT.meta.json (counts, CPU s, the programs + hist sha256s)."""
    import multiprocessing as mp
    import time
    from scripts import canary_check

    raw = (ROOT / HIST).read_bytes()
    if hashlib.sha256(raw).hexdigest() != HIST_SHA:
        raise SystemExit("token_field_hist.json sha256 differs from the frozen STOP C rule")
    splits = set(a.splits.split(","))
    if splits - {"train", "val_a"}:
        raise SystemExit("value labels: train and val_a only (R7)")
    programs = Path(a.programs)
    rows = [json.loads(x) for x in programs.read_text().splitlines()]
    rows = [r for r in rows if r["split"] in splits]
    if a.limit:
        rows = rows[:a.limit]
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    counts, cpu, t0 = Counter(), 0.0, time.time()
    manifest = programs.with_name("manifest.json")
    canaries = programs.with_name("canaries.jsonl")
    checks = {}
    sha = None

    def check(phase):
        nonlocal sha
        try:
            if sha is None:
                sha = json.loads(manifest.read_text())["canaries_sha256"]
            checks[phase] = canary_check.check(canaries, sha, workers=a.workers, require_both=True)
        except Exception as e:  # A missing or unreadable canary result is a miss.
            checks[phase] = {"ok": False, "misses": [f"{type(e).__name__}: {e}"]}
        return checks[phase]["ok"] is True

    def write_meta(void):
        meta = {"rows": len(rows), "counts": dict(counts), "cpu_s": round(cpu, 1),
                "wall_s": round(time.time() - t0, 1), "workers": a.workers,
                "programs_sha256": hashlib.sha256(programs.read_bytes()).hexdigest(),
                "hist_sha256": HIST_SHA, "splits": sorted(splits), "smoke": bool(a.limit), "void": void,
                "canaries_sha256": sha, "canary_checks": checks, "reuse": not a.legacy,
                "same_siblings": getattr(a, "same_siblings", 2)}
        Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(json.dumps(meta))

    if not check("before"):
        write_meta(void=True)
        raise SystemExit(4)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".value-labels-") as tmp:
        pending = Path(tmp) / out.name
        with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(not a.legacy, getattr(a, "same_siblings", 2))) as pool, \
                pending.open("w") as f:
            for n, (_, got, err, sec) in enumerate(pool.imap(_one, rows, chunksize=2)):
                cpu += sec
                if err:
                    counts[err] += 1
                    continue
                counts["programs"] += 1
                for r in got:
                    counts["labels"] += 1
                    counts["error:" + r["error"] if r["error"] else "ok"] += 1
                    f.write(json.dumps(r, sort_keys=True) + "\n")
                if (n + 1) % 200 == 0:
                    f.flush()
                    print(f"{n + 1}/{len(rows)} {dict(counts)} {time.time() - t0:.0f}s", flush=True)
        if not check("after"):
            write_meta(void=True)
            raise SystemExit(4)
        os.link(pending, out)
        write_meta(void=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--programs", required=True,
                    help="dataset programs.jsonl (--dataset), smoke JSONL with name + program, or 'seen' (smoke)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", action="store_true",
                    help="regenerate dataset rows and check NF hashes and the adjacent manifest's frozen canaries")
    ap.add_argument("--splits", default="train,val_a")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--same-siblings", type=int, choices=(1, 2), default=2)
    ap.add_argument("--legacy", action="store_true", help="disable per-program label reuse (reference comparison)")
    a = ap.parse_args()
    if a.dataset:
        return dataset_main(a)
    raw = (ROOT / HIST).read_bytes()
    if hashlib.sha256(raw).hexdigest() != HIST_SHA:
        raise SystemExit("token_field_hist.json sha256 differs from the frozen STOP C rule")
    from leaf_sibling_build import Empirical
    from polyzero import ir
    from polyzero.config import load_config
    from polyzero.model import fields as F
    cfg = load_config()
    c = F.codec_options(F.table())
    emp = Empirical(json.loads(raw), {})
    if a.programs == "seen":
        from codec_bakeoff import _load, sources
        progs = [(n, _load(s, cfg)) for n, s in sources([], 0)]
    else:
        progs = []
        for line in open(a.programs):
            r = json.loads(line)
            if "targets/h1" in r.get("name", "") or "targets/h2" in r.get("name", ""):
                raise SystemExit("refusing a held-out program (R7)")
            progs.append((r["name"], ir.from_dict(r["program"])))
    if a.limit:
        progs = progs[:a.limit]
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with out.open("w") as f:
        for name, prog in progs:
            for r in label_program(name, prog, cfg, emp, c, reuse=not a.legacy, same_siblings=a.same_siblings):
                counts[(r["kind"], r["error"] is not None)] += 1
                f.write(json.dumps(r, sort_keys=True) + "\n")
    meta = {"smoke": True, "reuse": not a.legacy, "same_siblings": a.same_siblings,
            "counts": {f"{k}{' error' if e else ''}": v for (k, e), v in sorted(counts.items())}}
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
