"""Practice run of the full step-7 chain in one command (practice data only, never a result).

Calls existing scripts as subprocesses without modifying or copying them:
  1. candidates   build_dataset_v0.py candidates --judge-raster native --allow-missing
  2. final        build_dataset_v0.py final
  3. precompute   precompute_step7.py (splits train,val_a)
  4. train        train_step7.py (bf16 on cuda, fp32 on cpu, with dataset canaries; requires clean git tree)
  5. eval_greedy  eval_step7.py greedy on seven and val_a512
  6. labels       value_labels.py --dataset (splits train,val_a)
  7. value_pre    value_precompute_step7.py
  8. value_train  train_value_step7.py on policy best.pt with canaries (requires clean git tree)
  9. eval_beam    eval_step7.py --decoder beam on seven, value weight 0 and 1 (B 8, K 16)
 10. identity     identity_9v.py --smoke --set seven, value weight 0 and 1
 11. r6           r6_gate.py, checkpoint against itself
 12. summary      DIR/summary.json + DIR/summary.md

--from STAGE (or re-running an incomplete stage) moves existing STAGE output aside as STAGE.old-N and
starts fresh without --resume, preserving any half-finished last.pt inside STAGE.old-N.
Refuses output directories under targets/ and any held-out or test split (never targets/h1, targets/h2, or stop_d.py).
"""
import argparse
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BATCH_SIZE = 256
STAGES = (
    "candidates", "final", "precompute", "train", "eval_greedy",
    "labels", "value_pre", "value_train", "eval_beam", "identity", "r6", "summary",
)
GPU_STAGES = frozenset({"train", "value_train"})
POOL_STAGES = frozenset({"candidates", "final", "precompute", "labels", "value_pre"})  # one thread per worker process
CLEAN_TREE_STAGES = ("train", "value_train")
HIDE_GPU_ENV = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""}
DEFAULT_TIMEOUTS = {
    "candidates": 43200, "final": 1800, "precompute": 21600, "train": 50400,
    "eval_greedy": 7200, "labels": 28800, "value_pre": 21600, "value_train": 21600,
    "eval_beam": 3600, "identity": 3600, "r6": 7200, "summary": 300,
}
DISALLOWED_ARGS = frozenset({"held_out", "test", "val_b", "h1", "h2", "stop_d.py"})


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _git_commit() -> str:
    res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def _check_out_dir(out_arg: str) -> Path:
    raw = Path(out_arg)
    for cand in (raw, raw.resolve()):
        if "targets" in cand.parts:
            raise SystemExit(f"refusing output directory under targets/: {out_arg}")
        for idx, part in enumerate(cand.parts):
            if part.lower() in ("h1", "h2") and idx > 0 and cand.parts[idx - 1] == "targets":
                raise SystemExit(f"refusing held-out target path (targets/h1, targets/h2): {out_arg}")
    return raw.resolve()


def _parse_timeouts(items: list[str]) -> dict[str, float]:
    timeouts = dict(DEFAULT_TIMEOUTS)
    for item in items:
        stage, raw_val = item.split("=", 1) if "=" in item else (None, item)
        if stage is not None and stage not in timeouts:
            raise SystemExit(f"unknown stage in --timeout: {stage!r}")
        val = float(raw_val)
        if val <= 0:
            raise SystemExit(f"timeout must be positive: {item!r}")
        if stage is not None:
            timeouts[stage] = val
        else:
            timeouts = {s: val for s in timeouts}
    return timeouts


def _stage_outputs(out_dir: Path, stage: str) -> tuple[list[Path], list[Path]]:
    ds = out_dir / "dataset"
    table = {
        "candidates": ([ds / "candidates.jsonl", ds / "canaries.jsonl", ds / "candidates_meta.json"],
                       [ds / "candidates.jsonl", ds / "canaries.jsonl", ds / "candidates_meta.json"]),
        "final": ([ds / "programs.jsonl", ds / "manifest.json"], [ds / "programs.jsonl", ds / "manifest.json"]),
        "precompute": ([out_dir / "precompute" / "precompute_meta.json", out_dir / "precompute" / "index.jsonl"],
                       [out_dir / "precompute"]),
        "train": ([out_dir / "train" / "best.pt", out_dir / "train" / "log.jsonl"], [out_dir / "train"]),
        "eval_greedy": ([out_dir / "eval_greedy" / "seven.jsonl", out_dir / "eval_greedy" / "val_a512.jsonl"],
                        [out_dir / "eval_greedy"]),
        "labels": ([out_dir / "labels" / "value_labels.jsonl", out_dir / "labels" / "value_labels.jsonl.meta.json"],
                   [out_dir / "labels"]),
        "value_pre": ([out_dir / "value_pre" / "value_meta.json", out_dir / "value_pre" / "index.jsonl"],
                      [out_dir / "value_pre"]),
        "value_train": ([out_dir / "value_train" / "best.pt", out_dir / "value_train" / "report_val.json",
                         out_dir / "value_train" / "log.jsonl"], [out_dir / "value_train"]),
        "eval_beam": ([out_dir / "eval_beam" / "seven_w0.jsonl", out_dir / "eval_beam" / "seven_w1.jsonl"],
                      [out_dir / "eval_beam"]),
        "identity": ([out_dir / "identity" / "w0" / "summary.json", out_dir / "identity" / "w1" / "summary.json"],
                     [out_dir / "identity"]),
        "r6": ([out_dir / "r6" / "result.json"], [out_dir / "r6"]),
        "summary": ([out_dir / "summary.json", out_dir / "summary.md"],
                    [out_dir / "summary.json", out_dir / "summary.md"]),
    }
    return table[stage]


def _outputs_present(out_dir: Path, stage: str) -> bool:
    return all(p.is_file() for p in _stage_outputs(out_dir, stage)[0])


def _output_bytes(out_dir: Path, stage: str) -> int:
    total = 0
    for p in _stage_outputs(out_dir, stage)[1]:
        if p.is_symlink():
            continue
        if p.is_file():
            total += p.stat().st_size
        elif p.is_dir():
            for root, _, files in os.walk(p, followlinks=False):
                for name in files:
                    fp = Path(root) / name
                    if not fp.is_symlink() and fp.is_file():
                        total += fp.stat().st_size
    return total


def _move_aside(out_dir: Path, stage: str) -> None:
    existing = [p for p in _stage_outputs(out_dir, stage)[1] if p.exists() or p.is_symlink()]
    log_path = out_dir / "logs" / f"{stage}.log"
    if not existing and not log_path.exists():
        return
    n = 1
    while (out_dir / f"{stage}.old-{n}").exists() or (out_dir / "logs" / f"{stage}.old-{n}.log").exists():
        n += 1
    if existing:
        if len(existing) == 1 and existing[0].is_dir() and existing[0] == out_dir / stage:
            existing[0].rename(out_dir / f"{stage}.old-{n}")
        else:
            old_dir = out_dir / f"{stage}.old-{n}"
            old_dir.mkdir(parents=True, exist_ok=True)
            for p in existing:
                shutil.move(str(p), str(old_dir / p.name))
    if log_path.exists():
        log_path.rename(out_dir / "logs" / f"{stage}.old-{n}.log")


def _canaries_sha(out_dir: Path) -> str:
    for meta_name in ("manifest.json", "candidates_meta.json"):
        meta = _read_json(out_dir / "dataset" / meta_name)
        if meta and meta.get("canaries_sha256"):
            return meta["canaries_sha256"]
    can_path = out_dir / "dataset" / "canaries.jsonl"
    if not can_path.is_file():
        raise SystemExit(f"missing {can_path} needed for training canaries")
    return hashlib.sha256(can_path.read_bytes()).hexdigest()


def _r6_ckpt(out_dir: Path) -> Path:
    v_ckpt = out_dir / "value_train" / "best.pt"
    return v_ckpt if v_ckpt.is_file() else out_dir / "train" / "best.pt"


def _stage_commands(stage: str, out_dir: Path, args: argparse.Namespace) -> list[list[str]]:
    py = sys.executable
    sc = ROOT / "scripts"
    ds = out_dir / "dataset"
    pre = out_dir / "precompute"
    cw = str(min(args.workers, 4))
    if stage == "candidates":
        return [[py, str(sc / "build_dataset_v0.py"), "candidates", "--out", str(ds), "--train", str(args.train),
                 "--held", str(args.held), "--plain-probe", str(args.plain_probe),
                 "--workers", str(args.workers), "--judge-raster", "native", "--judge-hidden", args.judge_hidden,
                 "--allow-missing",
                 *(["--kinds", *args.kinds] if args.kinds else [])]]
    if stage == "final":
        return [[py, str(sc / "build_dataset_v0.py"), "final", "--out", str(ds)]]
    if stage == "precompute":
        return [[py, str(sc / "precompute_step7.py"), "--programs", str(ds / "programs.jsonl"),
                 "--manifest", str(ds / "manifest.json"), "--out", str(pre), "--splits", "train,val_a",
                 "--workers", str(args.workers)]]
    if stage == "train":
        cmd = [py, str(sc / "train_step7.py"), "--store", str(pre), "--preset", args.preset,
               "--samples", str(args.samples), "--out", str(out_dir / "train"), "--device", args.device,
               "--canaries", str(ds / "canaries.jsonl"), "--canaries-sha", _canaries_sha(out_dir),
               "--canary-workers", cw]
        if args.device == "cuda":
            cmd.append("--bf16")
        return [cmd]
    if stage == "eval_greedy":
        ckpt = str(out_dir / "train" / "best.pt")
        return [[py, str(sc / "eval_step7.py"), "--ckpt", ckpt, "--set", s, "--store", str(pre),
                 "--threads", str(args.threads), "--decoder", "greedy",
                 "--out", str(out_dir / "eval_greedy" / f"{s}.jsonl")] for s in ("seven", "val_a512")]
    if stage == "labels":
        return [[py, str(sc / "value_labels.py"), "--dataset", "--programs", str(ds / "programs.jsonl"),
                 "--splits", "train,val_a", "--workers", str(args.workers),
                 "--out", str(out_dir / "labels" / "value_labels.jsonl")]]
    if stage == "value_pre":
        return [[py, str(sc / "value_precompute_step7.py"), "--labels", str(out_dir / "labels" / "value_labels.jsonl"),
                 "--programs", str(ds / "programs.jsonl"), "--workers", str(args.workers),
                 "--out", str(out_dir / "value_pre")]]
    if stage == "value_train":
        return [[py, str(sc / "train_value_step7.py"), "--policy", str(out_dir / "train" / "best.pt"),
                 "--store", str(pre), "--value-store", str(out_dir / "value_pre"),
                 "--samples", str(args.value_samples), "--out", str(out_dir / "value_train"),
                 "--device", args.device, "--canaries", str(ds / "canaries.jsonl"),
                 "--canaries-sha", _canaries_sha(out_dir), "--canary-workers", cw]]
    if stage == "eval_beam":
        ckpt = str(out_dir / "value_train" / "best.pt")
        return [[py, str(sc / "eval_step7.py"), "--ckpt", ckpt, "--set", "seven", "--store", str(pre),
                 "--threads", str(args.threads), "--decoder", "beam", "--beam-b", "8", "--beam-k", "16",
                 "--value-weight", str(w), "--out", str(out_dir / "eval_beam" / f"seven_w{w}.jsonl")] for w in (0, 1)]
    if stage == "identity":
        ckpt = str(out_dir / "value_train" / "best.pt")
        extra = ["--limit", str(args.eval_limit)] if args.eval_limit > 0 else []
        return [[py, str(sc / "identity_9v.py"), "--ckpt", ckpt, "--out", str(out_dir / "identity" / f"w{w}"),
                 "--set", "seven", "--value-weight", str(w), "--threads", str(args.threads), "--smoke", *extra]
                for w in (0, 1)]
    if stage == "r6":
        ckpt = str(_r6_ckpt(out_dir))
        extra = ["--val-limit", str(args.eval_limit), "--a512-limit", str(args.eval_limit)] if args.eval_limit > 0 else []
        return [[py, str(sc / "r6_gate.py"), "--incumbent", ckpt, "--candidate", ckpt, "--store", str(pre),
                 "--val-split", "val_a", "--threads", str(args.threads),
                 "--out", str(out_dir / "r6" / "result.json"), *extra]]
    raise ValueError(stage)


def _validate_cmds(cmds: list[list[str]]) -> None:
    for cmd in cmds:
        for tok in cmd:
            if tok in DISALLOWED_ARGS or Path(tok).name in ("h1", "h2", "stop_d.py"):
                raise SystemExit(f"refusing disallowed argument/target in command: {tok!r}")


def _stage_env(stage: str, threads: int) -> dict[str, str]:
    env = {**os.environ, "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1" if stage in POOL_STAGES else str(threads)}
    if stage not in GPU_STAGES:
        env.update(HIDE_GPU_ENV)
    return env


def _run_one_subproc(cmd: list[str], env: dict[str, str], log_fh, timeout_s: float) -> tuple[int, float, int]:
    log_fh.write(f"$ {shlex.join(cmd)}\n")
    log_fh.flush()
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)
    timed_out = False

    def _kill_group():
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def _on_timeout():
        nonlocal timed_out
        timed_out = True
        _kill_group()

    def _on_sig(signum, _frame):
        _kill_group()
        raise SystemExit(128 + signum)

    prev_term, prev_int = signal.signal(signal.SIGTERM, _on_sig), signal.signal(signal.SIGINT, _on_sig)
    timer = threading.Timer(timeout_s, _on_timeout)
    timer.start()
    try:
        _, status, ru = os.wait4(proc.pid, 0)
    except BaseException:
        _kill_group()
        try:
            os.waitpid(proc.pid, 0)
        except ChildProcessError:
            pass
        raise
    finally:
        timer.cancel()
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
    if timed_out:
        log_fh.write(f"\n[rehearse_step7] TIMEOUT after {timeout_s}s\n")
        log_fh.flush()
        return 124, float(ru.ru_utime + ru.ru_stime), int(ru.ru_maxrss)
    return os.waitstatus_to_exitcode(status), float(ru.ru_utime + ru.ru_stime), int(ru.ru_maxrss)


def _append_stage_row(out_dir: Path, row: dict) -> None:
    with (out_dir / "stages.jsonl").open("a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def _latest_stage_rows(out_dir: Path) -> dict[str, dict]:
    return {row["stage"]: row for row in _read_jsonl(out_dir / "stages.jsonl")}


def _eval_jsonl_stats(path: Path) -> dict | None:
    rows = _read_jsonl(path)
    if not rows:
        return None
    ious = [float(r["iou"]) for r in rows]
    reasons, dead = Counter(), Counter()
    zeros = 0
    for r in rows:
        if r["iou"] == 0.0:
            zeros += 1
            reasons[r.get("error") or ",".join(sorted(set(r.get("gate") or ()))) or "zero_iou"] += 1
        if isinstance(r.get("dead"), dict):
            dead.update(r["dead"])
    out = {"n": len(rows), "mean_fast_iou": round(sum(ious) / len(ious), 5),
           "zero": zeros, "zero_reasons": dict(sorted(reasons.items()))}
    if dead:
        out["dead"] = dict(sorted(dead.items()))
    return out


def _train_throughput(log_path: Path, stage_wall_s: float | None) -> dict | None:
    events = _read_jsonl(log_path)
    if not events:
        return None
    start = next((e for e in events if e.get("event") == "start"), None)
    evals = [e for e in events if e.get("event") == "eval"]
    end = next((e for e in reversed(events) if e.get("event") == "end"), None)
    batch = start.get("batch") if start else None
    steps = end.get("step") if end else (evals[-1].get("step") if evals else None)
    samples_seen = int(steps * batch) if (steps is not None and batch is not None) else None
    wall = end.get("wall") if (end and end.get("wall") is not None) else stage_wall_s
    sps = round(samples_seen / wall, 2) if (samples_seen is not None and wall and wall > 0) else None
    return {"steps": steps, "batch": batch, "samples_seen": samples_seen,
            "wall_s": round(float(wall), 3) if wall is not None else None,
            "samples_per_s": sps, "events": events}


def _non_ok(meta_dict: dict | None, ok_keys: set[str]) -> dict | None:
    if not meta_dict or "counts" not in meta_dict:
        return None
    return {k: v for k, v in sorted(meta_dict["counts"].items()) if k not in ok_keys}


def _canary_events(info: dict | None) -> list[dict] | None:
    if not info:
        return None
    return [{"tag": e.get("tag"), "misses": e.get("misses"), "ok": e.get("ok")}
            for e in info["events"]
            if e.get("event") in ("canary", "canary_miss", "nan", "policy_changed", "box_overrun")]


def _build_summary(out_dir: Path, args: argparse.Namespace) -> dict:
    latest = _latest_stage_rows(out_dir)
    scale_factor = 80000.0 / args.train
    stage_table = [
        {"stage": s, "exit_code": latest[s]["exit_code"], "wall_s": latest[s]["wall_s"],
         "cpu_s": latest[s]["cpu_s"], "peak_rss_kb": latest[s]["peak_rss_kb"],
         "output_bytes": latest[s]["output_bytes"],
         "est_80k_wall_s": round(latest[s]["wall_s"] * scale_factor, 1)}
        for s in STAGES if s in latest
    ]
    cmeta = _read_json(out_dir / "dataset" / "candidates_meta.json")
    manifest = _read_json(out_dir / "dataset" / "manifest.json")
    pre_meta = _read_json(out_dir / "precompute" / "precompute_meta.json")
    lab_meta = _read_json(out_dir / "labels" / "value_labels.jsonl.meta.json")
    val_meta = _read_json(out_dir / "value_pre" / "value_meta.json")

    split_counts = Counter()
    for per_split in (manifest or {}).get("per_kind", {}).values():
        split_counts.update(per_split)
    excluded_totals = Counter()
    for reasons in (manifest or {}).get("excluded_per_kind", {}).values():
        excluded_totals.update(reasons)

    value_skipped = len(val_meta.get("skipped") or {}) if val_meta else None
    counts = {
        "train_target_n": args.train,
        "candidates_total_target": cmeta.get("total") if cmeta else None,
        "programs": manifest.get("programs") if manifest else None,
        "programs_by_split": dict(sorted(split_counts.items())) if split_counts else None,
        "positions": pre_meta["counts"].get("positions") if pre_meta else None,
        "precompute_programs": pre_meta["counts"].get("ok") if pre_meta else None,
        "value_label_rows": lab_meta["counts"].get("labels") if lab_meta else None,
        "value_label_programs": lab_meta["counts"].get("programs") if lab_meta else None,
        "value_children": val_meta["counts"].get("children") if val_meta else None,
        "value_programs": val_meta["counts"].get("programs") if val_meta else None,
        "value_skipped": value_skipped,
    }
    pol_info = _train_throughput(out_dir / "train" / "log.jsonl", latest["train"]["wall_s"] if "train" in latest else None)
    val_info = _train_throughput(out_dir / "value_train" / "log.jsonl",
                                 latest["value_train"]["wall_s"] if "value_train" in latest else None)
    training_throughput = {
        "policy": {k: v for k, v in pol_info.items() if k != "events"} if pol_info else None,
        "value": {k: v for k, v in val_info.items() if k != "events"} if val_info else None,
    }
    eg_seven = _eval_jsonl_stats(out_dir / "eval_greedy" / "seven.jsonl")
    eg_val = _eval_jsonl_stats(out_dir / "eval_greedy" / "val_a512.jsonl")
    eb_w0 = _eval_jsonl_stats(out_dir / "eval_beam" / "seven_w0.jsonl")
    eb_w1 = _eval_jsonl_stats(out_dir / "eval_beam" / "seven_w1.jsonl")
    id_w0 = _read_json(out_dir / "identity" / "w0" / "summary.json")
    id_w1 = _read_json(out_dir / "identity" / "w1" / "summary.json")
    r6_res = _read_json(out_dir / "r6" / "result.json")
    val_rep = _read_json(out_dir / "value_train" / "report_val.json")

    issues = {
        "missing_kinds": cmeta.get("missing_kinds") if cmeta else None,
        "candidate_shortfall": cmeta.get("shortfall") if cmeta else None,
        "final_shortfall": manifest.get("shortfall") if manifest else None,
        "excluded_totals": dict(sorted(excluded_totals.items())) if manifest else None,
        "nf_repairs": sum(manifest.get("nf_repairs_per_kind", {}).values()) if manifest else None,
        "precompute_issues": _non_ok(pre_meta, {"ok", "positions"}),
        "train_events": _canary_events(pol_info),
        "eval_greedy_zeros": {k: {"zero": d["zero"], "reasons": d["zero_reasons"]} if d else None
                              for k, d in (("seven", eg_seven), ("val_a512", eg_val))},
        "labels_issues": _non_ok(lab_meta, {"programs", "labels", "ok"}),
        "value_pre_issues": _non_ok(val_meta, {"label_rows", "programs", "children"}),
        "value_pre_skipped": value_skipped,
        "value_train_events": _canary_events(val_info),
        "eval_beam_issues": {k: {f: d[f] for f in ("zero", "zero_reasons", "dead") if f in d} if d else None
                             for k, d in (("w0", eb_w0), ("w1", eb_w1))},
        "identity_fallbacks_and_diffs": {
            tag: {k: d["counts"][k] for k in ("diff", "greedy_diff", "beam_diff",
                                              "scalar_fallbacks", "scalar_fallback_counts", "vacuous")}
            for tag, d in (("w0", id_w0), ("w1", id_w1)) if d
        } or None,
        "r6_reasons": r6_res.get("reasons") if r6_res else None,
    }
    pol_end = next((e for e in reversed(pol_info["events"]) if e.get("event") == "end"), None) if pol_info else None
    val_end = next((e for e in reversed(val_info["events"]) if e.get("event") == "end"), None) if val_info else None
    metrics = {
        "train": {"best_val_nll_per_token": pol_end.get("best"), "best_step": pol_end.get("best_step"),
                  "steps": pol_end.get("step")} if pol_end else None,
        "eval_greedy": {"seven": eg_seven, "val_a512": eg_val} if (eg_seven or eg_val) else None,
        "value_train": {
            "best_val_mse": val_end.get("best") if val_end else None,
            "best_step": val_end.get("best_step") if val_end else None,
            **{k: val_rep.get(k) if val_rep else None
               for k in ("mse", "mae", "within_sibling_spearman", "top1_by_class")},
        } if (val_end or val_rep) else None,
        "eval_beam": {"w0": eb_w0, "w1": eb_w1} if (eb_w0 or eb_w1) else None,
        "identity": {tag: {"verdict": d["verdict"], "scalar_ops": d["counts"]["scalar_ops"]} if d else None
                     for tag, d in (("w0", id_w0), ("w1", id_w1))} if (id_w0 or id_w1) else None,
        "r6": {k: r6_res.get(k) for k in ("verdict", "incumbent", "candidate")} if r6_res else None,
    }
    return {
        "note": "practice run, never a result",
        "preset": args.preset, "device": args.device, "workers": args.workers, "threads": args.threads,
        "samples": args.samples, "value_samples": args.value_samples,
        "clean_tree_stages": list(CLEAN_TREE_STAGES),
        "from_behavior": "--from STAGE (and re-running an incomplete stage) moves existing STAGE output aside as "
                         "STAGE.old-N and restarts fresh without --resume (half-finished last.pt is preserved in STAGE.old-N).",
        "scale_up_note": f"Estimate only: linear scaling in --train programs (x{scale_factor:.2f} from {args.train} to 80000). "
                         "--held and --plain-probe are small here, so the candidates estimate is rough. "
                         "Training scales with --samples and fixed/capped eval sets do not scale past their cap.",
        "scale_up_est_80k_total_wall_s": round(sum(r["est_80k_wall_s"] for r in stage_table), 1),
        "stages": stage_table, "counts": counts, "training_throughput": training_throughput,
        "issues": issues, "practice_run_never_a_result": metrics,
        "clean_weights": {"ran": False, "deleted": []},
    }


def _render_summary_md(summary: dict) -> str:
    lines = [
        "# Step-7 Rehearsal Summary", "",
        f"Preset: `{summary['preset']}` | Device: `{summary['device']}` | Workers: `{summary['workers']}` | "
        f"Threads: `{summary['threads']}`",
        f"Clean git tree required for stages: `{', '.join(summary['clean_tree_stages'])}` "
        "(`identity_9v.py` also requires a clean tree when run without `--smoke`).",
        f"Resume note: {summary['from_behavior']}", "",
        "## Stages and 80,000-program linear estimate", "", f"*{summary['scale_up_note']}*", "",
        "| Stage | Exit | Wall (s) | CPU (s) | Peak RSS (MB) | Output (bytes) | Est 80k Wall (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *[f"| {r['stage']} | {r['exit_code']} | {r['wall_s']:.2f} | {r['cpu_s']:.2f} | "
          f"{r['peak_rss_kb'] / 1024.0:.1f} | {r['output_bytes']} | {r['est_80k_wall_s']:.1f} |"
          for r in summary["stages"]],
        f"\nEstimated total wall time at 80,000 programs (linear estimate): "
        f"**{summary['scale_up_est_80k_total_wall_s']:.1f} s**",
    ]
    for title, key in (("Programs, positions, and value rows", "counts"),
                       ("Training throughput (samples/s)", "training_throughput"),
                       ("Errors, shortfalls, and fallbacks", "issues"),
                       ("practice run, never a result", "practice_run_never_a_result")):
        lines.extend(["", f"## {title}", "", "```json\n" + json.dumps(summary[key], indent=2, sort_keys=True) + "\n```"])
    cw = summary["clean_weights"]
    if cw["ran"]:
        lines.extend(["", "## Clean weights", ""])
        lines.extend(
            [f"- `{i['path']}`: sha256 `{i['sha256']}` ({i['bytes']} bytes, deleted)" for i in cw["deleted"]]
            or ["- No `*.pt` files found under output directory."]
        )
    return "\n".join(lines) + "\n"


def _write_summary(out_dir: Path, summary: dict) -> None:
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (out_dir / "summary.md").write_text(_render_summary_md(summary))


def _clean_weights(out_dir: Path) -> list[dict]:
    deleted = []
    for root, _, files in os.walk(out_dir, followlinks=False):
        for name in sorted(files):
            if not name.endswith(".pt"):
                continue
            p = Path(root) / name
            if p.is_symlink() or not p.is_file():
                continue
            data = p.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            p.unlink()
            rel = str(p.relative_to(out_dir))
            deleted.append({"path": rel, "sha256": sha, "bytes": len(data)})
            print(f"deleted {rel} sha256={sha}", flush=True)
    return deleted


def _run_summary_stage(out_dir: Path, args: argparse.Namespace, git_sha: str) -> None:
    t0, c0, start_ts = time.time(), time.process_time(), time.strftime("%Y-%m-%dT%H:%M:%S%z")
    _write_summary(out_dir, _build_summary(out_dir, args))
    (out_dir / "logs" / "summary.log").write_text(f"wrote {out_dir / 'summary.json'} and {out_dir / 'summary.md'}\n")
    _append_stage_row(out_dir, {
        "stage": "summary", "command": "summary", "exit_code": 0,
        "wall_s": round(time.time() - t0, 3), "cpu_s": round(time.process_time() - c0, 3),
        "peak_rss_kb": 0, "output_bytes": _output_bytes(out_dir, "summary"),
        "start_time": start_ts, "end_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_commit": git_sha,
    })


def _fail_with_tail(stage: str, rc: int, log_path: Path) -> None:
    tail = log_path.read_text(errors="replace").splitlines()[-30:] if log_path.is_file() else []
    print("\n".join([f"stage {stage!r} failed with exit code {rc} (last {len(tail)} lines of {log_path}):", *tail]),
          file=sys.stderr, flush=True)
    raise SystemExit(rc if rc > 0 else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, required=True)
    ap.add_argument("--preset", required=True)
    ap.add_argument("--samples", type=int, required=True)
    ap.add_argument("--value-samples", type=int, required=True)
    ap.add_argument("--held", type=int, default=24, help="held-out programs per kind (the real build: 1000)")
    ap.add_argument("--kinds", nargs="+", help="only these train kinds. val_a is seed 36 of every 40, so a cell needs 37 "
                    "seeds: use --train 150 or more per kind, or few kinds (shield rock_cluster with --train 300)")
    ap.add_argument("--plain-probe", type=int, default=16, help="probe seeds per plain cell (the real build: 200)")
    ap.add_argument("--judge-hidden", choices=("numpy", "native"), default="numpy")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--from", dest="from_stage", default=None, choices=STAGES,
                    help="restart from STAGE (moves existing STAGE output aside as STAGE.old-N; does not --resume)")
    ap.add_argument("--to", dest="to_stage", default=None, choices=STAGES)
    ap.add_argument("--clean-weights", action="store_true")
    ap.add_argument("--timeout", action="append", default=[], help="override stage timeout (SECONDS or STAGE=SECONDS)")
    args = ap.parse_args(argv)

    if args.train < 1 or args.samples < 1 or args.value_samples < 1:
        raise SystemExit("--train, --samples and --value-samples must be >= 1")
    if args.samples % BATCH_SIZE or args.value_samples % BATCH_SIZE:
        raise SystemExit(f"--samples and --value-samples must be multiples of {BATCH_SIZE} (trainer default --batch)")
    if args.workers < 1 or args.threads < 1 or args.eval_limit < 0:
        raise SystemExit("--workers and --threads must be >= 1 and --eval-limit >= 0")

    out_dir = _check_out_dir(args.out)
    timeouts = _parse_timeouts(args.timeout)
    from_idx = 0 if args.from_stage is None else STAGES.index(args.from_stage)
    to_idx = len(STAGES) - 1 if args.to_stage is None else STAGES.index(args.to_stage)
    if from_idx > to_idx:
        raise SystemExit(f"--from {args.from_stage} is after --to {args.to_stage}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(exist_ok=True)
    git_sha = _git_commit()
    if args.from_stage is not None:
        for stage in STAGES[from_idx:to_idx + 1]:
            _move_aside(out_dir, stage)

    latest = _latest_stage_rows(out_dir)
    ran_any = False
    for stage in STAGES[from_idx:to_idx + 1]:
        already_ok = (args.from_stage is None and not (stage == "summary" and ran_any)
                      and stage in latest and latest[stage]["exit_code"] == 0 and _outputs_present(out_dir, stage))
        if already_ok:
            print(f"[skip] {stage}", flush=True)
            continue
        if args.from_stage is None:
            _move_aside(out_dir, stage)
        ran_any = True
        if stage == "summary":
            print("[run] summary", flush=True)
            _run_summary_stage(out_dir, args, git_sha)
            continue
        cmds = _stage_commands(stage, out_dir, args)
        _validate_cmds(cmds)
        env = _stage_env(stage, args.threads)
        log_path = out_dir / "logs" / f"{stage}.log"
        start_ts, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
        deadline = t0 + timeouts[stage]
        rc, cpu_s, max_rss = 0, 0.0, 0
        print(f"[run] {stage}", flush=True)
        with log_path.open("w") as log_fh:
            for cmd in cmds:
                rc, c_s, rss = _run_one_subproc(cmd, env, log_fh, max(0.001, deadline - time.time()))
                cpu_s += c_s
                max_rss = max(max_rss, rss)
                if rc != 0:
                    break
        _append_stage_row(out_dir, {
            "stage": stage, "command": " && ".join(shlex.join(c) for c in cmds), "exit_code": rc,
            "wall_s": round(time.time() - t0, 3), "cpu_s": round(cpu_s, 3), "peak_rss_kb": max_rss,
            "output_bytes": _output_bytes(out_dir, stage), "start_time": start_ts,
            "end_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_commit": git_sha,
        })
        if rc != 0:
            _fail_with_tail(stage, rc, log_path)

    if args.clean_weights and to_idx >= STAGES.index("summary"):
        deleted = _clean_weights(out_dir)
        summary = _read_json(out_dir / "summary.json") or _build_summary(out_dir, args)
        summary["clean_weights"] = {"ran": True, "deleted": deleted}
        _write_summary(out_dir, summary)


if __name__ == "__main__":
    main()
