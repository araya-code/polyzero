"""Apply DECISIONS D55 (beam value weight selection and confirmation on val_a512).

  python scripts/d55_value_weight.py --ckpt C --store STORE --out DIR
         [--workers 4] [--threads 4] [--identity SUMMARY.json] [--smoke N]

Pre-registered rules (D55):
  - Grid: w in {0, 1, 3, 10}; B=8, K=16, native=scalar, fp32 on CPU, GPU hidden.
  - Programs: eval_step7.val_a512 order; block 1 = 0-191, block 2 = 192-383 (--smoke N uses N-program blocks).
  - Cost guard: first 16 programs of block 1 (all 4 w) decide from seconds only; predicted (1)+(2) > 12 h -> halve blocks.
  - Select on block 1: w > 0 with highest mean Fast IoU (tie -> smaller w).
  - Confirm on block 2: w* vs 0 paired by program, 10,000 bootstrap resamples (seed 0), 2.5%/97.5% percentiles;
    verdict W=<w*> if lower bound > 0 else W=0 (prefixed SMOKE_ with --smoke).
  - Never val-B, test, targets/m1v2, targets/h1 or targets/h2.
"""
import argparse
import json
import math
import multiprocessing as mp
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.model import inputs  # noqa: E402
from polyzero.model.brain_v1 import load_weights, make  # noqa: E402
from polyzero.model.provenance import provenance, require_clean  # noqa: E402
from scripts.build_dataset_v0 import kinds_v1  # noqa: E402
from scripts.eval_step7 import beam_score, val_a512  # noqa: E402

GRID = (0, 1, 3, 10)
BLOCK_SIZE = 192
PILOT_SIZE = 16
GUARD_HOURS = 12.0
BEAM_B = 8
BEAM_K = 16
NATIVE = "scalar"
BOOT_N = 10000
BOOT_SEED = 0

_ORIG_BEAM_SCORE = beam_score
_WORKER_MODEL = None
_WORKER_CFG = None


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


def _validate_identity(path, ckpt_sha256):
    """Verify the 9(v) identity SUMMARY.json is PASS, matches ckpt_sha256, and used value_weight == 0."""
    if not path:
        raise SystemExit("refusing: --identity SUMMARY.json is required unless --smoke")
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"refusing: --identity file does not exist: {path}")
    try:
        data = json.loads(p.read_text())
    except ValueError as e:
        raise SystemExit(f"refusing: invalid JSON in --identity {path}: {e}") from None
    if not isinstance(data, dict):
        raise SystemExit(f"refusing: --identity {path} is not a JSON object")
    if data.get("verdict") != "PASS":
        raise SystemExit(f"refusing: --identity verdict is {data.get('verdict')!r}, expected 'PASS'")
    prov = data.get("provenance")
    id_sha = prov.get("ckpt_sha256") if isinstance(prov, dict) and "ckpt_sha256" in prov else data.get("ckpt_sha256")
    if id_sha != ckpt_sha256:
        raise SystemExit(f"refusing: --identity ckpt_sha256 {id_sha!r} != {ckpt_sha256!r}")
    vw = data.get("value_weight")
    if isinstance(vw, bool) or not isinstance(vw, (int, float)) or not math.isfinite(float(vw)) or float(vw) != 0.0:
        raise SystemExit(f"refusing: --identity value_weight is {vw!r}, expected 0")


def _worker_init(ckpt_path, threads):
    global _WORKER_MODEL, _WORKER_CFG
    if torch.cuda.is_available():
        raise RuntimeError("refusing: hide the GPU (D55 runs fp32 on CPU)")
    torch.set_num_threads(threads)
    _WORKER_CFG = load_config()
    if ckpt_path is not None:
        z = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m = make(z["preset"], _WORKER_CFG)
        load_weights(m, z["model"])
        m.eval()
        _WORKER_MODEL = m


def _worker_eval(task):
    block_id, w, name, prog = task
    row = beam_score(_WORKER_MODEL, name, prog, _WORKER_CFG, B=BEAM_B, K=BEAM_K, native=NATIVE,
                     value_weight=float(w))
    return block_id, int(w), name, row


def _row_key(row):
    return (row["block"], int(row["w"]), row["name"])


def _load_existing(out, run_meta):
    """Load DIR/meta.json and DIR/rows.jsonl on restart, refusing any mismatched provenance/setting or double row."""
    meta_path = out / "meta.json"
    if meta_path.exists():
        try:
            old_meta = json.loads(meta_path.read_text())
        except ValueError as e:
            raise SystemExit(f"refusing: invalid JSON in {meta_path}: {e}") from None
        for k, v in run_meta.items():
            if old_meta.get(k) != v:
                raise SystemExit(f"refusing restart: {k} changed ({old_meta.get(k)!r} -> {v!r})")
    rows_by_key = {}
    rows_path = out / "rows.jsonl"
    if rows_path.exists():
        for lineno, line in enumerate(rows_path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as e:
                raise SystemExit(f"refusing: invalid JSON in {rows_path}:{lineno}: {e}") from None
            for k in ("ckpt_sha256", "git", "threads", "smoke", "b", "k", "native"):
                if k in row and row[k] != run_meta[k]:
                    raise SystemExit(f"refusing restart: {rows_path}:{lineno} {k} mismatch "
                                     f"({row[k]!r} != {run_meta[k]!r})")
            if row.get("ckpt_sha256") != run_meta["ckpt_sha256"]:
                raise SystemExit(f"refusing restart: missing or mismatched ckpt_sha256 in {rows_path}:{lineno}")
            if not all(k in row for k in ("block", "w", "name")):
                raise SystemExit(f"refusing: malformed row in {rows_path}:{lineno}")
            key = _row_key(row)
            if key in rows_by_key:
                raise SystemExit(f"error: duplicate row in {rows_path}: {key}")
            rows_by_key[key] = row
    return rows_by_key


def _score_missing(tasks, rows_by_key, rows_path, model, cfg, ckpt_path, run_meta, workers, threads):
    """Score any (block, w, name, prog) tasks not yet in rows_by_key and append each to DIR/rows.jsonl."""
    todo = [(b, int(w), name, prog) for b, w, name, prog in tasks if (b, int(w), name) not in rows_by_key]
    if not todo:
        return

    def record(block_id, w, name, eval_row):
        key = (block_id, int(w), name)
        if key in rows_by_key:
            raise SystemExit(f"error: duplicate row for {key}")
        row = dict(
            eval_row,
            block=block_id,
            w=int(w),
            name=name,
            ckpt_sha256=run_meta["ckpt_sha256"],
            git=run_meta["git"],
            threads=threads,
            smoke=run_meta["smoke"],
        )
        rows_by_key[key] = row
        fh.write(json.dumps(row, allow_nan=False) + "\n")
        fh.flush()

    with rows_path.open("a") as fh:
        if workers == 1:
            torch.set_num_threads(threads)
            for block_id, w, name, prog in todo:
                eval_row = beam_score(model, name, prog, cfg, B=BEAM_B, K=BEAM_K, native=NATIVE,
                                      value_weight=float(w))
                record(block_id, w, name, eval_row)
        else:
            stubbed = beam_score is not _ORIG_BEAM_SCORE
            ctx = mp.get_context("fork" if stubbed else "spawn")
            init_ckpt = None if stubbed else str(ckpt_path)
            with ctx.Pool(workers, initializer=_worker_init, initargs=(init_ckpt, threads)) as pool:
                for block_id, w, name, eval_row in pool.imap_unordered(_worker_eval, todo):
                    record(block_id, w, name, eval_row)


def _decide_cost_guard(pilot_seconds: list[float], pilot_n: int, block_n: int, workers: int) -> dict:
    """Decide from seconds ONLY whether predicted (1)+(2) exceeds 12 h."""
    sum_seconds = float(sum(pilot_seconds))
    n_evals = len(pilot_seconds)
    wall_pilot = sum_seconds / workers
    sec_per_eval = sum_seconds / n_evals
    sec_per_prog_all_w = wall_pilot / pilot_n
    # Part (1) evaluates all 4 grid weights on block_n programs; part (2) evaluates 2 weights (w* and 0).
    predicted_seconds = (4 * block_n + 2 * block_n) * (sec_per_eval / workers)
    predicted_hours = predicted_seconds / 3600.0
    halved = predicted_hours > GUARD_HOURS
    used_block_n = max(1, block_n // 2) if halved else block_n
    return {
        "pilot_programs": pilot_n,
        "pilot_rows": n_evals,
        "workers": workers,
        "sum_seconds": round(sum_seconds, 4),
        "seconds_per_program_all_w": round(sec_per_prog_all_w, 4),
        "seconds_per_eval": round(sec_per_eval, 4),
        "predicted_seconds": round(predicted_seconds, 4),
        "predicted_hours": round(predicted_hours, 6),
        "limit_hours": GUARD_HOURS,
        "halved": halved,
        "block_size": block_n,
        "used_block_size": used_block_n,
    }


def _zero_reason(row):
    return row.get("error") or ",".join(sorted(set(row.get("gate") or []))) or "zero_iou"


def _arm_stats(rows, family_map):
    ious = [float(r["iou"]) for r in rows]
    secs = [float(r["seconds"]) for r in rows]
    leaves = sum(int((r.get("stats") or {}).get("leaves_valued", 0)) for r in rows)
    total_sec = sum(secs)
    zero_reasons = defaultdict(int)
    by_fam = defaultdict(list)
    by_bud = defaultdict(list)
    for r in rows:
        iou = float(r["iou"])
        if iou == 0.0:
            zero_reasons[_zero_reason(r)] += 1
        parts = r["name"].split("/")
        kind = parts[0] if len(parts) == 4 else "unknown"
        budget = parts[1] if len(parts) == 4 else "unknown"
        by_fam[family_map.get(kind, "unknown")].append(iou)
        by_bud[budget].append(iou)

    def group_summary(groups):
        return {
            k: {"n": len(v), "mean_iou": sum(v) / len(v), "zero": sum(x == 0.0 for x in v)}
            for k, v in sorted(groups.items())
        }

    return {
        "n": len(rows),
        "mean_iou": sum(ious) / len(ious),
        "zero": sum(x == 0.0 for x in ious),
        "zero_reasons": dict(sorted(zero_reasons.items())),
        "seconds_total": total_sec,
        "seconds_per_program": total_sec / len(rows),
        "leaves_valued": leaves,
        "leaves_per_sec": (leaves / total_sec) if total_sec > 0.0 else 0.0,
        "by_family": group_summary(by_fam),
        "by_budget": group_summary(by_bud),
    }


def select_block1(rows_by_key, block1_names):
    """Select w* > 0 on block 1 with highest mean Fast IoU (tie -> smaller w)."""
    means = {}
    for w in GRID:
        vals = []
        for name in block1_names:
            key = (1, w, name)
            if key not in rows_by_key:
                raise SystemExit(f"error: missing block 1 row {key}")
            vals.append(float(rows_by_key[key]["iou"]))
        means[w] = sum(vals) / len(vals)
    w_star = max((1, 3, 10), key=lambda w: (means[w], -w))
    return w_star, means


def confirm_block2(rows_by_key, block2_names, w_star):
    """Paired bootstrap confirmation on block 2 (w* vs 0, 10,000 resamples, seed 0; lower bound > 0)."""
    ious_0, ious_w = [], []
    for name in block2_names:
        k0, kw = (2, 0, name), (2, w_star, name)
        if k0 not in rows_by_key:
            raise SystemExit(f"error: missing block 2 row {k0}")
        if kw not in rows_by_key:
            raise SystemExit(f"error: missing block 2 row {kw}")
        ious_0.append(float(rows_by_key[k0]["iou"]))
        ious_w.append(float(rows_by_key[kw]["iou"]))
    diffs = np.asarray(ious_w, dtype=np.float64) - np.asarray(ious_0, dtype=np.float64)
    rng = np.random.default_rng(BOOT_SEED)
    n = len(diffs)
    idx = rng.integers(0, n, size=(BOOT_N, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_low, ci_high = (float(x) for x in np.percentile(boot_means, [2.5, 97.5]))
    passed = ci_low > 0.0
    return {
        "n": n,
        "w_star": w_star,
        "mean_diff": float(diffs.mean()),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "boot_n": BOOT_N,
        "boot_seed": BOOT_SEED,
        "passed": passed,
    }


def _seven_stats(rows_by_key, seven_names, w_values):
    out = {}
    for w in w_values:
        rows = []
        for name in seven_names:
            key = ("seven", w, name)
            if key not in rows_by_key:
                raise SystemExit(f"error: missing seven row {key}")
            rows.append(rows_by_key[key])
        ious = [float(r["iou"]) for r in rows]
        secs = [float(r["seconds"]) for r in rows]
        leaves = sum(int((r.get("stats") or {}).get("leaves_valued", 0)) for r in rows)
        total_sec = sum(secs)
        reasons = defaultdict(int)
        for r in rows:
            if float(r["iou"]) == 0.0:
                reasons[_zero_reason(r)] += 1
        out[str(w)] = {
            "n": len(rows),
            "mean_iou": sum(ious) / len(ious),
            "zero": sum(x == 0.0 for x in ious),
            "zero_reasons": dict(sorted(reasons.items())),
            "seconds_per_program": total_sec / len(rows),
            "leaves_valued": leaves,
            "leaves_per_sec": (leaves / total_sec) if total_sec > 0.0 else 0.0,
            "by_program": {r["name"]: float(r["iou"]) for r in rows},
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--identity", default=None)
    ap.add_argument("--smoke", type=int, default=None, metavar="N")
    a = ap.parse_args(argv)

    if torch.cuda.is_available():
        raise SystemExit("refusing: hide the GPU (D55 runs fp32 on CPU)")
    for p_arg in (a.ckpt, a.store, a.out, a.identity):
        _check_not_held_out(p_arg)
    if a.workers < 1 or a.threads < 1:
        raise SystemExit("refusing: --workers and --threads must be >= 1")
    if a.smoke is not None and a.smoke < 1:
        raise SystemExit("refusing: --smoke N must be >= 1")

    is_smoke = a.smoke is not None
    if not is_smoke:
        require_clean()

    ckpt_path = Path(a.ckpt)
    if not ckpt_path.is_file():
        raise SystemExit(f"refusing: checkpoint does not exist: {a.ckpt}")

    cfg = load_config()
    z = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = make(z["preset"], cfg)
    missing = load_weights(model, z["model"])
    if any(k.startswith("leaf.") or k == "value_q" for k in missing):
        raise SystemExit(f"refusing: checkpoint lacks value weights ({missing[:3]})")
    try:
        inputs.check_value_stage(z, 1.0)
        if not is_smoke:
            inputs.check_certified(z)
    except ValueError as e:
        raise SystemExit(f"refusing: {e}") from None
    model.eval()

    prov = provenance(
        ckpt=str(ckpt_path),
        d55_script=str(Path(__file__).resolve()),
        eval_step7_script=str(ROOT / "scripts" / "eval_step7.py"),
    )
    if not is_smoke:
        _validate_identity(a.identity, prov["ckpt_sha256"])

    block_n = a.smoke if is_smoke else BLOCK_SIZE
    progs = val_a512(a.store, cfg, 2 * block_n)
    if len(progs) < 2 * block_n:
        raise SystemExit(f"refusing: store has {len(progs)} val-A programs, need {2 * block_n}")
    block1_all = progs[:block_n]
    block2_all = progs[block_n : 2 * block_n]
    seven_progs = [(p.stem, ir.load(p)) for p in sorted((ROOT / "examples").glob("[0-9a-z]*.yaml"))]

    run_meta = {
        "ckpt_sha256": prov["ckpt_sha256"],
        "git": prov["git"],
        "config_sha256": prov["config_sha256"],
        "fields_sha256": prov["fields_sha256"],
        "d55_script_sha256": prov["d55_script_sha256"],
        "eval_step7_script_sha256": prov["eval_step7_script_sha256"],
        "store": str(Path(a.store).resolve()),
        "workers": a.workers,
        "threads": a.threads,
        "b": BEAM_B,
        "k": BEAM_K,
        "native": NATIVE,
        "smoke": a.smoke,
    }

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_by_key = _load_existing(out, run_meta)
    meta_path = out / "meta.json"
    if not meta_path.exists():
        meta_path.write_text(json.dumps(run_meta, indent=2, allow_nan=False) + "\n")
    rows_path = out / "rows.jsonl"

    # 1. Pilot (first 16 programs of block 1, all 4 w) + Cost guard (seconds ONLY).
    pilot_n = min(PILOT_SIZE, block_n)
    pilot_progs = block1_all[:pilot_n]
    pilot_tasks = [(1, w, name, prog) for name, prog in pilot_progs for w in GRID]
    _score_missing(pilot_tasks, rows_by_key, rows_path, model, cfg, ckpt_path, run_meta, a.workers, a.threads)
    pilot_secs = []
    for name, _ in pilot_progs:
        for w in GRID:
            key = (1, w, name)
            if key not in rows_by_key:
                raise SystemExit(f"error: missing pilot row {key}")
            pilot_secs.append(float(rows_by_key[key]["seconds"]))
    guard = _decide_cost_guard(pilot_secs, pilot_n, block_n, a.workers)
    (out / "guard.json").write_text(json.dumps(guard, indent=2, allow_nan=False) + "\n")

    used_n = guard["used_block_size"]
    block1 = block1_all[:used_n]
    block2 = block2_all[:used_n]
    block1_names = [name for name, _ in block1]
    block2_names = [name for name, _ in block2]

    # 2. Finish block 1 and select w*.
    block1_tasks = [(1, w, name, prog) for name, prog in block1 for w in GRID]
    _score_missing(block1_tasks, rows_by_key, rows_path, model, cfg, ckpt_path, run_meta, a.workers, a.threads)
    w_star, b1_means = select_block1(rows_by_key, block1_names)
    select_doc = {
        "block1_n": len(block1),
        "selected_w": w_star,
        "means": {str(w): b1_means[w] for w in GRID},
        "guard_halved": guard["halved"],
    }
    (out / "select.json").write_text(json.dumps(select_doc, indent=2, allow_nan=False) + "\n")

    # 3. Confirm on block 2 (only w* and 0).
    block2_tasks = [(2, w, name, prog) for name, prog in block2 for w in (0, w_star)]
    _score_missing(block2_tasks, rows_by_key, rows_path, model, cfg, ckpt_path, run_meta, a.workers, a.threads)
    confirm = confirm_block2(rows_by_key, block2_names, w_star)

    # 4. Report the 7 (D55).
    seven_names = [name for name, _ in seven_progs]
    seven_tasks = [("seven", w, name, prog) for name, prog in seven_progs for w in (0, w_star)]
    _score_missing(seven_tasks, rows_by_key, rows_path, model, cfg, ckpt_path, run_meta, a.workers, a.threads)

    train_k, held_k = kinds_v1()
    family_map = {k: f for k, (f, _) in {**train_k, **held_k}.items()}

    b1_arms = {
        str(w): _arm_stats([rows_by_key[(1, w, name)] for name in block1_names], family_map)
        for w in GRID
    }
    b2_arms = {
        str(w): _arm_stats([rows_by_key[(2, w, name)] for name in block2_names], family_map)
        for w in (0, w_star)
    }
    all_val_rows = (
        [rows_by_key[(1, w, name)] for name in block1_names for w in GRID]
        + [rows_by_key[(2, w, name)] for name in block2_names for w in (0, w_star)]
    )
    total_sec = sum(float(r["seconds"]) for r in all_val_rows)
    total_leaves = sum(int((r.get("stats") or {}).get("leaves_valued", 0)) for r in all_val_rows)
    sec_per_prog = total_sec / len(all_val_rows)
    leaves_per_sec = (total_leaves / total_sec) if total_sec > 0.0 else 0.0

    frozen_w = w_star if confirm["passed"] else 0
    base_verdict = f"W={frozen_w}"
    verdict = f"SMOKE_{base_verdict}" if is_smoke else base_verdict

    summary = {
        "verdict": verdict,
        "frozen_w": frozen_w,
        "smoke": a.smoke,
        "guard": guard,
        "part1": {"n": len(block1), "selected_w": w_star, "arms": b1_arms},
        "part2": {**confirm, "arms": b2_arms},
        "seven": _seven_stats(rows_by_key, seven_names, (0, w_star)),
        "seconds_per_program": sec_per_prog,
        "leaves_valued": total_leaves,
        "leaves_per_sec": leaves_per_sec,
        "settings": {
            "b": BEAM_B,
            "k": BEAM_K,
            "native": NATIVE,
            "threads": a.threads,
            "workers": a.workers,
            "grid": list(GRID),
            "block_size": block_n,
            "used_block_size": used_n,
            "boot_n": BOOT_N,
            "boot_seed": BOOT_SEED,
            "guard_hours": GUARD_HOURS,
            "identity": a.identity,
        },
        "provenance": prov,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "verdict": verdict,
        "frozen_w": frozen_w,
        "selected_w": w_star,
        "part2_mean_diff": confirm["mean_diff"],
        "ci_low": confirm["ci_low"],
        "ci_high": confirm["ci_high"],
        "guard_halved": guard["halved"],
        "seconds_per_program": sec_per_prog,
        "leaves_valued": total_leaves,
        "leaves_per_sec": leaves_per_sec,
    }, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
