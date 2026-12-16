"""9(v) identity check (step-7 advisor review change 15): prove the scalar search kernel matches the reference kernel.

  python scripts/identity_9v.py --ckpt RUN/best.pt --out OUTDIR [--set m1v2|seven] [--limit 0]
        [--b 8] [--k 16] [--value-weight W] [--threads 4] [--eval-rows FILE.jsonl --eval-m1v2 FILE.jsonl]

Usable-checkpoint check (pre-registered), reported first: greedy decodes build on >= 40/45 (targets/m1v2) and
val-A Fast IoU >= 0.5 (from --eval-rows, whose rows must carry the same ckpt_sha256). Not usable -> verdict
NOT_USABLE, exit 5, unless --smoke (verdict prefixed SMOKE, never counts). --set seven and --limit need --smoke.
Never opens or accepts targets/h1 or targets/h2.
"""
import argparse
import contextlib
import inspect
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.ir.schema import to_dict  # noqa: E402
from polyzero.kernel import build, scalar_arm  # noqa: E402
from polyzero.model import decode_v1, inputs  # noqa: E402
from polyzero.model.brain_v1 import load_weights, make  # noqa: E402
from polyzero.model.provenance import provenance, require_clean  # noqa: E402

M1V2_MIN_BUILT = 40
M1V2_TOTAL = 45
VAL_A_MIN_IOU = 0.5
DISALLOWED_SETS = {"held_out", "test", "val_b", "h1", "h2"}


def _check_not_held_out(value):
    """Never allow any path under targets/h1 or targets/h2 (refuse immediately)."""
    if value is None:
        return
    if re.search(r"targets[/\\]h[12](?:$|[/\\])", str(value)):
        raise SystemExit(f"refusing held-out target path (targets/h1, targets/h2): {value}")
    try:
        inputs.refuse_held_out(value)
    except ValueError as e:
        raise SystemExit(str(e)) from None


def _load_eval_jsonl(path, ckpt_sha256, kind):
    """Load eval rows and verify every row carries the exact ckpt_sha256 and comes from an allowed split."""
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"refusing: {kind} eval file does not exist: {path}")
    rows = []
    for lineno, line in enumerate(p.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as e:
            raise SystemExit(f"refusing: invalid JSON in {path}:{lineno}: {e}") from None
        if not isinstance(row, dict):
            raise SystemExit(f"refusing: {path}:{lineno} is not a JSON object")
        got_sha = row.get("ckpt_sha256")
        if got_sha != ckpt_sha256:
            raise SystemExit(f"refusing: ckpt_sha256 mismatch in {path}:{lineno}: {got_sha!r} != {ckpt_sha256!r}")
        row_set = row.get("set")
        if row_set is not None:
            if str(row_set) in DISALLOWED_SETS:
                raise SystemExit(f"refusing: disallowed split {row_set!r} in {path}:{lineno}")
            if kind == "val_a" and not str(row_set).startswith("val_a"):
                raise SystemExit(f"refusing: expected val_a rows in {path}:{lineno}, got set={row_set!r}")
            if kind == "m1v2" and str(row_set) != "m1v2":
                raise SystemExit(f"refusing: expected m1v2 rows in {path}:{lineno}, got set={row_set!r}")
        if kind == "val_a":
            iou = row.get("iou")
            if isinstance(iou, bool) or not isinstance(iou, (int, float)) or not math.isfinite(float(iou)):
                raise SystemExit(f"refusing: missing or invalid iou in {path}:{lineno}")
        rows.append(row)
    if not rows:
        raise SystemExit(f"refusing: {kind} eval file is empty: {path}")
    if kind == "m1v2":
        names = [r.get("name") for r in rows if r.get("name") is not None]
        if len(set(names)) != len(names) or len(rows) > M1V2_TOTAL:
            raise SystemExit(f"refusing: invalid m1v2 eval rows in {path} (count={len(rows)})")
    return rows


def _row_built(row):
    """True when a greedy eval row finished and built without error."""
    if "built" in row:
        return bool(row["built"])
    return row.get("error") is None and row.get("parts") is not None


def _load_programs(set_name, limit=0):
    """Load the 45 (targets/m1v2) or the 7 (examples/). Never targets/h1 or targets/h2."""
    if set_name == "m1v2":
        paths = sorted((ROOT / "targets" / "m1v2").glob("[0-9]*.yaml"))
        if len(paths) != M1V2_TOTAL:
            raise SystemExit(f"expected {M1V2_TOTAL} m1v2 programs, found {len(paths)}")
    else:
        paths = sorted((ROOT / "examples").glob("[0-9a-z]*.yaml"))
        if len(paths) != 7:
            raise SystemExit(f"expected 7 example programs, found {len(paths)}")
    progs = [(p.stem, ir.load(p)) for p in paths]
    return progs[:limit] if limit > 0 else progs


def _beam_accepts_value_weight(beam_fn):
    params = inspect.signature(beam_fn).parameters
    return "value_weight" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


@contextlib.contextmanager
def _capture_scalar_caches(enabled):
    """Track every BuildCache instantiated by decode_v1 during a scalar-arm decode."""
    caches = []
    if not enabled:
        yield caches
        return
    orig_bc = decode_v1.BuildCache

    def tracked_bc(*args, **kwargs):
        bc = orig_bc(*args, **kwargs)
        caches.append(bc)
        return bc

    decode_v1.BuildCache = tracked_bc
    try:
        yield caches
    finally:
        decode_v1.BuildCache = orig_bc


def _call_beam(model, tgt, cfg, B, K, native, value_weight=0.0):
    """Run decode_v1.beam for one arm, passing value_weight only when non-zero, and return (BeamResult, Counter)."""
    kwargs = {"B": B, "K": K, "native": native}
    if value_weight != 0.0:
        kwargs["value_weight"] = value_weight
    with _capture_scalar_caches(native == "scalar") as caches:
        result = decode_v1.beam(model, tgt, cfg, **kwargs)
    counts = Counter()
    for bc in caches:
        arm = getattr(bc, "native", None)
        if arm is not None and hasattr(arm, "counts"):
            counts.update(arm.counts)
    return result, counts


def _unpack_finished(item):
    """Extract (logp, V, score, tokens, program, extra) from a BeamResult.finished entry."""
    if isinstance(item, dict):
        return {
            "logp": item.get("logp"),
            "V": item.get("V", item.get("v")),
            "score": item.get("score"),
            "tokens": item["tokens"],
            "program": item["program"],
            "extra": (),
        }
    if hasattr(item, "tokens") and hasattr(item, "program"):
        return {
            "logp": getattr(item, "logp", None),
            "V": getattr(item, "V", getattr(item, "v", None)),
            "score": getattr(item, "score", None),
            "tokens": item.tokens,
            "program": item.program,
            "extra": (),
        }
    if isinstance(item, (tuple, list)):
        if len(item) == 3:
            return {"logp": item[0], "V": None, "score": None, "tokens": item[1], "program": item[2], "extra": ()}
        if len(item) == 5 and isinstance(item[3], list):
            return {"logp": item[1], "V": item[2], "score": item[0], "tokens": item[3], "program": item[4], "extra": ()}
        if len(item) >= 4 and isinstance(item[1], list):
            return {"logp": item[0], "V": None, "score": None, "tokens": item[1], "program": item[2],
                    "extra": tuple(item[3:])}
    raise ValueError(f"unsupported finished entry layout: {item!r}")


def _build_finished(finished, cfg, native_arm=None):
    """Build every finished program with the given arm (None = reference kernel)."""
    out = []
    for item in finished:
        prog = _unpack_finished(item)["program"]
        try:
            parts = build(prog, cfg) if native_arm is None else build(prog, cfg, native=native_arm)
        except Exception as e:  # noqa: BLE001 - capture any kernel/IR difference between arms
            out.append((None, f"{type(e).__name__}:{getattr(e, 'code', '')}:{e}"))
        else:
            out.append((parts, None))
    return out


def _face_bytes(mesh):
    sizes = np.array([len(f) for f in mesh.faces], dtype=np.int64)
    flat = np.array([i for f in mesh.faces for i in f], dtype=np.int64)
    return sizes.tobytes() + flat.tobytes()


def _eq_exact(a, b):
    """Exact comparison without float tolerance and without NaN==NaN via object identity."""
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) \
            and not isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_eq_exact(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_eq_exact(x, y) for x, y in zip(a, b))
    return a == b


def _json_val(v):
    if isinstance(v, float) and not math.isfinite(v):
        return repr(v)
    return v


def _diff(field, index, **extra):
    out = {"field": field, "index": index}
    for k, v in extra.items():
        out[k] = _json_val(v)
    return out


def _first_token_diff(a, b):
    for j, (x, y) in enumerate(zip(a, b)):
        if not _eq_exact(x, y):
            return j
    return min(len(a), len(b))


def _first_vertex_diff(a, b):
    if a.shape != b.shape or len(a.shape) != 2:
        return None
    for j in range(a.shape[0]):
        if a[j].tobytes() != b[j].tobytes():
            return j
    return None


def _compare_meshes(idx, r_parts, r_err, s_parts, s_err):
    if r_err != s_err:
        return _diff("mesh_error", idx, ref=r_err, scalar=s_err)
    if r_parts is None or s_parts is None:
        return None
    if len(r_parts) != len(s_parts):
        return _diff("mesh_parts", idx, ref=len(r_parts), scalar=len(s_parts))
    for p_idx, (x, y) in enumerate(zip(r_parts, s_parts)):
        if x.name != y.name:
            return _diff("part_name", idx, part_index=p_idx, ref=x.name, scalar=y.name)
        if x.parent != y.parent or x.color != y.color:
            return _diff("part_meta", idx, part_index=p_idx)
        if x.mesh.verts.shape != y.mesh.verts.shape or x.mesh.verts.dtype != y.mesh.verts.dtype \
                or x.mesh.verts.tobytes() != y.mesh.verts.tobytes():
            return _diff("verts", idx, part_index=p_idx, vertex_index=_first_vertex_diff(x.mesh.verts, y.mesh.verts))
        if _face_bytes(x.mesh) != _face_bytes(y.mesh) or x.mesh.faces != y.mesh.faces:
            f_idx = next((j for j, (fa, fb) in enumerate(zip(x.mesh.faces, y.mesh.faces)) if fa != fb),
                         min(len(x.mesh.faces), len(y.mesh.faces)))
            return _diff("faces", idx, part_index=p_idx, face_index=f_idx)
        if x.mesh.seams != y.mesh.seams:
            return _diff("seams", idx, part_index=p_idx)
        if x.frame.shape != y.frame.shape or x.frame.dtype != y.frame.dtype or x.frame.tobytes() != y.frame.tobytes():
            return _diff("frame", idx, part_index=p_idx)
    return None


def _compare_arms(ref_res, sca_res, ref_builds, sca_builds):
    """Compare reference and scalar-arm BeamResults + built meshes without tolerance. -> (equal, first_diff)."""
    if len(ref_res.finished) != len(sca_res.finished):
        return False, _diff("n_finished", min(len(ref_res.finished), len(sca_res.finished)),
                            ref=len(ref_res.finished), scalar=len(sca_res.finished))

    ref_items = [_unpack_finished(it) for it in ref_res.finished]
    sca_items = [_unpack_finished(it) for it in sca_res.finished]

    def _order_key(it):
        return (repr(it["score"]), repr(it["logp"]), repr(it["V"]), json.dumps(it["tokens"], sort_keys=True))

    same_multiset = len(ref_items) > 1 and sorted(_order_key(x) for x in ref_items) == \
        sorted(_order_key(x) for x in sca_items)

    for idx, (r_it, s_it) in enumerate(zip(ref_items, sca_items)):
        if not _eq_exact(r_it["logp"], s_it["logp"]):
            field = "finished_order" if same_multiset else "logp"
            return False, _diff(field, idx, ref=r_it["logp"], scalar=s_it["logp"])
        if r_it["V"] is not None or s_it["V"] is not None:
            if not _eq_exact(r_it["V"], s_it["V"]):
                field = "finished_order" if same_multiset else "V"
                return False, _diff(field, idx, ref=r_it["V"], scalar=s_it["V"])
        if r_it["score"] is not None or s_it["score"] is not None:
            if not _eq_exact(r_it["score"], s_it["score"]):
                field = "finished_order" if same_multiset else "score"
                return False, _diff(field, idx, ref=r_it["score"], scalar=s_it["score"])
        if not _eq_exact(r_it["extra"], s_it["extra"]):
            return False, _diff("finished_order" if same_multiset else "score_extra", idx)
        if not _eq_exact(r_it["tokens"], s_it["tokens"]):
            if same_multiset:
                return False, _diff("finished_order", idx)
            return False, _diff("tokens", idx, token_index=_first_token_diff(r_it["tokens"], s_it["tokens"]))
        if to_dict(r_it["program"]) != to_dict(s_it["program"]):
            return False, _diff("program", idx)
        mesh_diff = _compare_meshes(idx, *ref_builds[idx], *sca_builds[idx])
        if mesh_diff is not None:
            return False, mesh_diff

    for attr in ("scores", "values"):
        if hasattr(ref_res, attr) or hasattr(sca_res, attr):
            rv, sv = getattr(ref_res, attr, None), getattr(sca_res, attr, None)
            if not _eq_exact(rv, sv):
                idx = next((j for j, (x, y) in enumerate(zip(rv or [], sv or [])) if not _eq_exact(x, y)), None)
                return False, _diff(attr, idx)

    if ref_res.dead != sca_res.dead:
        key = next(k for k in sorted(set(ref_res.dead) | set(sca_res.dead))
                   if ref_res.dead.get(k) != sca_res.dead.get(k))
        return False, _diff("dead", key, ref=ref_res.dead.get(key), scalar=sca_res.dead.get(key))

    if ref_res.reason != sca_res.reason:
        return False, _diff("reason", None, ref=ref_res.reason, scalar=sca_res.reason)

    if not _eq_exact(ref_res.tokens, sca_res.tokens):
        return False, _diff("tokens", _first_token_diff(ref_res.tokens, sca_res.tokens))

    return True, None


def _check_usable(a, model, cfg, ckpt_sha256):
    """Run the pre-registered usable-checkpoint check. Returns (usable_dict, cached_m1v2_greedy)."""
    cached = {}
    val_a_rows = _load_eval_jsonl(a.eval_rows, ckpt_sha256, "val_a") if a.eval_rows else None
    m1v2_rows = _load_eval_jsonl(a.eval_m1v2, ckpt_sha256, "m1v2") if a.eval_m1v2 else None

    if val_a_rows is not None:
        val_a_n = len(val_a_rows)
        val_a_iou = sum(float(r["iou"]) for r in val_a_rows) / val_a_n
        val_a_ok = val_a_iou >= VAL_A_MIN_IOU
    else:
        val_a_n, val_a_iou, val_a_ok = 0, None, False

    m1v2_built, m1v2_total, m1v2_ok = None, None, False
    if m1v2_rows is not None:
        m1v2_total = len(m1v2_rows)
        m1v2_built = sum(1 for r in m1v2_rows if _row_built(r))
        m1v2_ok = m1v2_total == M1V2_TOTAL and m1v2_built >= M1V2_MIN_BUILT
    elif not a.smoke and val_a_ok:
        m1v2_progs = _load_programs("m1v2", 0)
        m1v2_total = len(m1v2_progs)
        m1v2_built = 0
        for name, prog in m1v2_progs:
            tgt = decode_v1.TargetInfo.of(prog, cfg)
            ref_res, _ = _call_beam(model, tgt, cfg, B=1, K=1, native=None, value_weight=0.0)
            ref_builds = _build_finished(ref_res.finished, cfg, native_arm=None)
            if ref_builds and ref_builds[0][0] is not None and ref_builds[0][1] is None:
                m1v2_built += 1
            cached[name] = (tgt, ref_res, ref_builds)
        m1v2_ok = m1v2_total == M1V2_TOTAL and m1v2_built >= M1V2_MIN_BUILT

    ok = bool(val_a_ok and m1v2_ok)
    reasons = []
    if val_a_rows is None:
        reasons.append("eval_rows not provided")
    elif not val_a_ok:
        reasons.append(f"val_a_fast_iou {val_a_iou:.5f} < {VAL_A_MIN_IOU}")
    if m1v2_rows is None and m1v2_built is None:
        reasons.append("m1v2_built not evaluated")
    elif not m1v2_ok:
        reasons.append(f"m1v2_built {m1v2_built}/{m1v2_total} < {M1V2_MIN_BUILT}/{M1V2_TOTAL}")

    info = {
        "ok": ok,
        "m1v2_built": m1v2_built,
        "m1v2_total": m1v2_total,
        "m1v2_min": M1V2_MIN_BUILT,
        "val_a_fast_iou": None if val_a_iou is None else round(val_a_iou, 5),
        "val_a_min": VAL_A_MIN_IOU,
        "val_a_n": val_a_n,
        "reasons": reasons,
    }
    return info, cached


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", default="m1v2", choices=["m1v2", "seven"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--b", type=int, default=8)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--value-weight", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval-rows", default=None)
    ap.add_argument("--eval-m1v2", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="dirty tree and non-usable checkpoint allowed; verdict is prefixed SMOKE and never counts")
    a = ap.parse_args(argv)

    if torch.cuda.is_available():
        raise SystemExit("refusing: hide the GPU (9(v) runs fp32 on CPU)")
    for path_arg in (a.ckpt, a.out, a.eval_rows, a.eval_m1v2):
        _check_not_held_out(path_arg)
    if a.b < 1 or a.k < 1 or a.threads < 1 or a.limit < 0:
        raise SystemExit("refusing: --b, --k, --threads must be >= 1 and --limit >= 0")
    if a.value_weight != 0.0 and not _beam_accepts_value_weight(decode_v1.beam):
        raise SystemExit("refusing: --value-weight != 0 but decode_v1.beam does not accept value_weight")
    if not Path(a.ckpt).is_file():
        raise SystemExit(f"refusing: checkpoint does not exist: {a.ckpt}")
    if not a.smoke:
        require_clean()
        if a.set != "m1v2" or a.limit != 0:
            raise SystemExit("refusing: a verdict that counts needs all of --set m1v2 (--limit 0) unless --smoke")
        if not a.eval_rows:
            raise SystemExit("refusing: --eval-rows is required for the usable-checkpoint check unless --smoke")
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: one run per directory")

    torch.set_num_threads(a.threads)
    cfg = load_config()
    prov = provenance(ckpt=a.ckpt, eval_rows=a.eval_rows, eval_m1v2=a.eval_m1v2)
    prov.update(scalar_arm.provenance())

    z = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = make(z["preset"], cfg)
    missing = load_weights(model, z["model"])
    if a.value_weight != 0.0 and any(k.startswith("leaf.") or k == "value_q" for k in missing):
        raise SystemExit(f"refusing: --value-weight != 0 but checkpoint lacks value weights ({missing[:3]})")
    try:
        inputs.check_value_stage(z, a.value_weight)
        if not a.smoke:
            inputs.check_certified(z)
    except ValueError as e:
        raise SystemExit(f"refusing: {e}") from None
    model.eval()

    usable_info, cached_greedy = _check_usable(a, model, cfg, prov["ckpt_sha256"])

    out.mkdir(parents=True)
    print(json.dumps({"usable": usable_info}, allow_nan=False), flush=True)

    rows = []
    if not usable_info["ok"] and not a.smoke:
        (out / "rows.jsonl").write_text("")
        summary = {
            "verdict": "NOT_USABLE",
            "smoke": False,
            "set": a.set,
            "limit": a.limit,
            "b": a.b,
            "k": a.k,
            "value_weight": a.value_weight,
            "threads": a.threads,
            "ckpt": str(a.ckpt),
            "ckpt_step": z.get("step"),
            "usable": usable_info,
            "counts": {
                "programs": 0, "rows": 0, "equal": 0, "diff": 0,
                "greedy_equal": 0, "greedy_diff": 0, "beam_equal": 0, "beam_diff": 0,
                "scalar_ops": 0, "scalar_finalize": 0, "scalar_fallbacks": 0,
                "scalar_fallback_counts": {}, "vacuous": True,
            },
            "first_failure": {"reason": "not_usable", "details": usable_info["reasons"]},
            "provenance": prov,
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(json.dumps(summary, allow_nan=False), flush=True)
        return 5

    progs = _load_programs(a.set, a.limit)
    total_fallback_counts = Counter()
    first_failure = None

    with (out / "rows.jsonl").open("w") as f:
        for name, prog in progs:
            cached_entry = cached_greedy.get(name) if a.set == "m1v2" else None
            tgt = cached_entry[0] if cached_entry is not None else decode_v1.TargetInfo.of(prog, cfg)
            for decoder, B, K, vw in (("greedy", 1, 1, 0.0), ("beam", a.b, a.k, a.value_weight)):
                t0 = time.time()
                if decoder == "greedy" and cached_entry is not None:
                    _, ref_res, ref_builds = cached_entry
                else:
                    ref_res, _ = _call_beam(model, tgt, cfg, B=B, K=K, native=None, value_weight=vw)
                    ref_builds = _build_finished(ref_res.finished, cfg, native_arm=None)

                sca_res, counts = _call_beam(model, tgt, cfg, B=B, K=K, native="scalar", value_weight=vw)
                finish_arm = scalar_arm.Arm(cfg)
                sca_builds = _build_finished(sca_res.finished, cfg, native_arm=finish_arm)
                counts.update(finish_arm.counts)

                equal, first_diff = _compare_arms(ref_res, sca_res, ref_builds, sca_builds)
                scalar_ops = int(counts.get("native_ops", 0))
                scalar_finalize = int(counts.get("native_finalize", 0))
                fallback_counts = {k: int(v) for k, v in sorted(counts.items()) if "fallback" in k}
                scalar_fallbacks = sum(fallback_counts.values())
                total_fallback_counts.update(fallback_counts)

                row = {
                    "name": name,
                    "decoder": decoder,
                    "b": B,
                    "k": K,
                    "value_weight": vw,
                    "equal": equal,
                    "first_difference": first_diff,
                    "n_finished": len(ref_res.finished),
                    "n_finished_scalar": len(sca_res.finished),
                    "scalar_ops": scalar_ops,
                    "scalar_finalize": scalar_finalize,
                    "scalar_fallbacks": scalar_fallbacks,
                    "scalar_fallback_counts": fallback_counts,
                    "scalar_counts": {k: int(v) for k, v in sorted(counts.items())},
                    "seconds": round(time.time() - t0, 2),
                }
                rows.append(row)
                if not equal and first_failure is None:
                    first_failure = {"name": name, "decoder": decoder, "first_difference": first_diff}
                f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()

    total_scalar_ops = sum(r["scalar_ops"] for r in rows)
    total_scalar_finalize = sum(r["scalar_finalize"] for r in rows)
    total_scalar_fallbacks = sum(r["scalar_fallbacks"] for r in rows)
    vacuous = total_scalar_ops <= 0
    diff_count = sum(1 for r in rows if not r["equal"])
    ok = (diff_count == 0) and (not vacuous)
    if vacuous and first_failure is None:
        first_failure = {"reason": "zero_scalar_ops"}
    base_verdict = "PASS" if ok else "FAIL"
    verdict = f"SMOKE_{base_verdict}" if a.smoke else base_verdict

    summary = {
        "verdict": verdict,
        "smoke": bool(a.smoke),
        "set": a.set,
        "limit": a.limit,
        "b": a.b,
        "k": a.k,
        "value_weight": a.value_weight,
        "threads": a.threads,
        "ckpt": str(a.ckpt),
        "ckpt_step": z.get("step"),
        "usable": usable_info,
        "counts": {
            "programs": len(progs),
            "rows": len(rows),
            "equal": len(rows) - diff_count,
            "diff": diff_count,
            "greedy_equal": sum(1 for r in rows if r["decoder"] == "greedy" and r["equal"]),
            "greedy_diff": sum(1 for r in rows if r["decoder"] == "greedy" and not r["equal"]),
            "beam_equal": sum(1 for r in rows if r["decoder"] == "beam" and r["equal"]),
            "beam_diff": sum(1 for r in rows if r["decoder"] == "beam" and not r["equal"]),
            "scalar_ops": total_scalar_ops,
            "scalar_finalize": total_scalar_finalize,
            "scalar_fallbacks": total_scalar_fallbacks,
            "scalar_fallback_counts": {k: int(v) for k, v in sorted(total_fallback_counts.items())},
            "vacuous": vacuous,
        },
        "first_failure": first_failure,
        "provenance": prov,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, allow_nan=False), flush=True)
    return 0 if ok else 6


if __name__ == "__main__":
    raise SystemExit(main())
