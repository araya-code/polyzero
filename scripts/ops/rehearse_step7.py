"""Practice run of the full step-7 chain in one command (practice data only, never a result).

Calls existing scripts as subprocesses without modifying or copying them:
  1. candidates   build_dataset_v0.py candidates --judge-raster native --allow-missing
  2. final        build_dataset_v0.py final
  3. precompute   precompute_step7.py (splits train,val_a)
  4. train        train_step7.py (bf16 on cuda, fp32 on cpu, with dataset canaries)
  5. eval_greedy  eval_step7.py greedy on seven and val_a512
  6. labels       value_labels.py --dataset (splits train,val_a)
  7. value_pre    value_precompute_step7.py
  8. value_train  train_value_step7.py on policy best.pt with canaries
  9. eval_beam    eval_step7.py --decoder beam on seven, value weight 0 and 1 (B 8, K 16)
 10. identity     identity_9v.py --smoke --set seven, value weight 0 and 1
 11. r6           r6_gate.py, checkpoint against itself
 12. summary      DIR/summary.json + DIR/summary.md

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

STAGES = (
    "candidates",
    "final",
    "precompute",
    "train",
    "eval_greedy",
    "labels",
    "value_pre",
    "value_train",
    "eval_beam",
    "identity",
    "r6",
    "summary",
)
GPU_STAGES = frozenset({"train", "value_train"})
HIDE_GPU_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "HIP_VISIBLE_DEVICES": "",
    "ROCR_VISIBLE_DEVICES": "",
}
DEFAULT_TIMEOUTS = {
    "candidates": 43200,
    "final": 1800,
    "precompute": 21600,
    "train": 50400,
    "eval_greedy": 7200,
    "labels": 28800,
    "value_pre": 21600,
    "value_train": 21600,
    "eval_beam": 3600,
    "identity": 3600,
    "r6": 7200,
    "summary": 300,
}
DISALLOWED_ARGS = frozenset({"held_out", "test", "val_b", "h1", "h2", "stop_d.py"})


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def _read_jsonl(path: Path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _git_commit() -> str:
    repo = Path(__file__).resolve().parents[2]
    res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True)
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
        if "=" in item:
            stage, raw_val = item.split("=", 1)
            if stage not in timeouts:
                raise SystemExit(f"unknown stage in --timeout: {stage!r}")
            val = float(raw_val)
            if val <= 0:
                raise SystemExit(f"timeout must be positive: {item!r}")
            timeouts[stage] = val
        else:
            val = float(item)
            if val <= 0:
                raise SystemExit(f"timeout must be positive: {item!r}")
            for stage in timeouts:
                timeouts[stage] = val
    return timeouts


def _stage_outputs(out_dir: Path, stage: str) -> tuple[list[Path], list[Path]]:
    """Return (required_paths, move_paths) for a stage."""
    ds = out_dir / "dataset"
    if stage == "candidates":
        files = [ds / "candidates.jsonl", ds / "canaries.jsonl", ds / "candidates_meta.json"]
        return files, files
    if stage == "final":
        files = [ds / "programs.jsonl", ds / "manifest.json"]
        return files, files
    if stage == "precompute":
        d = out_dir / "precompute"
        return [d / "precompute_meta.json", d / "index.jsonl"], [d]
    if stage == "train":
        d = out_dir / "train"
        return [d / "best.pt", d / "log.jsonl"], [d]
    if stage == "eval_greedy":
        d = out_dir / "eval_greedy"
        return [d / "seven.jsonl", d / "val_a512.jsonl"], [d]
    if stage == "labels":
        d = out_dir / "labels"
        return [d / "value_labels.jsonl", d / "value_labels.jsonl.meta.json"], [d]
    if stage == "value_pre":
        d = out_dir / "value_pre"
        return [d / "value_meta.json", d / "index.jsonl"], [d]
    if stage == "value_train":
        d = out_dir / "value_train"
        return [d / "best.pt", d / "report_val.json", d / "log.jsonl"], [d]
    if stage == "eval_beam":
        d = out_dir / "eval_beam"
        return [d / "seven_w0.jsonl", d / "seven_w1.jsonl"], [d]
    if stage == "identity":
        d = out_dir / "identity"
        return [d / "w0" / "summary.json", d / "w1" / "summary.json"], [d]
    if stage == "r6":
        d = out_dir / "r6"
        return [d / "result.json"], [d]
    files = [out_dir / "summary.json", out_dir / "summary.md"]
    return files, files


def _outputs_present(out_dir: Path, stage: str) -> bool:
    req, _ = _stage_outputs(out_dir, stage)
    return all(p.is_file() for p in req)


def _output_bytes(out_dir: Path, stage: str) -> int:
    _, move_paths = _stage_outputs(out_dir, stage)
    total = 0
    for p in move_paths:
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
    _, move_paths = _stage_outputs(out_dir, stage)
    log_path = out_dir / "logs" / f"{stage}.log"
    existing = [p for p in move_paths if p.exists() or p.is_symlink()]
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
    manifest = _read_json(out_dir / "dataset" / "manifest.json")
    if manifest and manifest.get("canaries_sha256"):
        return manifest["canaries_sha256"]
    cmeta = _read_json(out_dir / "dataset" / "candidates_meta.json")
    if cmeta and cmeta.get("canaries_sha256"):
        return cmeta["canaries_sha256"]
    can_path = out_dir / "dataset" / "canaries.jsonl"
    if not can_path.is_file():
        raise SystemExit(f"missing {can_path} needed for training canaries")
    return hashlib.sha256(can_path.read_bytes()).hexdigest()


def _r6_ckpt(out_dir: Path) -> Path:
    v_ckpt = out_dir / "value_train" / "best.pt"
    if v_ckpt.is_file():
        return v_ckpt
    return out_dir / "train" / "best.pt"


def _stage_commands(stage: str, out_dir: Path, args: argparse.Namespace) -> list[list[str]]:
    py = sys.executable
    sc = ROOT / "scripts"
    ds = out_dir / "dataset"
    pre = out_dir / "precompute"
    cw = str(min(args.workers, 4))
    if stage == "candidates":
        return [[
            py, str(sc / "build_dataset_v0.py"), "candidates",
            "--out", str(ds),
            "--train", str(args.train),
            "--workers", str(args.workers),
            "--judge-raster", "native",
            "--allow-missing",
        ]]
    if stage == "final":
        return [[py, str(sc / "build_dataset_v0.py"), "final", "--out", str(ds)]]
    if stage == "precompute":
        return [[
            py, str(sc / "precompute_step7.py"),
            "--programs", str(ds / "programs.jsonl"),
            "--manifest", str(ds / "manifest.json"),
            "--out", str(pre),
            "--splits", "train,val_a",
            "--workers", str(args.workers),
        ]]
    if stage == "train":
        cmd = [
            py, str(sc / "train_step7.py"),
            "--store", str(pre),
            "--preset", args.preset,
            "--samples", str(args.samples),
            "--out", str(out_dir / "train"),
            "--device", args.device,
            "--canaries", str(ds / "canaries.jsonl"),
            "--canaries-sha", _canaries_sha(out_dir),
            "--canary-workers", cw,
        ]
        if args.device == "cuda":
            cmd.append("--bf16")
        return [cmd]
    if stage == "eval_greedy":
        ckpt = str(out_dir / "train" / "best.pt")
        return [
            [
                py, str(sc / "eval_step7.py"),
                "--ckpt", ckpt,
                "--set", s,
                "--store", str(pre),
                "--threads", str(args.threads),
                "--decoder", "greedy",
                "--out", str(out_dir / "eval_greedy" / f"{s}.jsonl"),
            ]
            for s in ("seven", "val_a512")
        ]
    if stage == "labels":
        return [[
            py, str(sc / "value_labels.py"),
            "--dataset",
            "--programs", str(ds / "programs.jsonl"),
            "--splits", "train,val_a",
            "--workers", str(args.workers),
            "--out", str(out_dir / "labels" / "value_labels.jsonl"),
        ]]
    if stage == "value_pre":
        return [[
            py, str(sc / "value_precompute_step7.py"),
            "--labels", str(out_dir / "labels" / "value_labels.jsonl"),
            "--programs", str(ds / "programs.jsonl"),
            "--workers", str(args.workers),
            "--out", str(out_dir / "value_pre"),
        ]]
    if stage == "value_train":
        return [[
            py, str(sc / "train_value_step7.py"),
            "--policy", str(out_dir / "train" / "best.pt"),
            "--store", str(pre),
            "--value-store", str(out_dir / "value_pre"),
            "--samples", str(args.value_samples),
            "--out", str(out_dir / "value_train"),
            "--device", args.device,
            "--canaries", str(ds / "canaries.jsonl"),
            "--canaries-sha", _canaries_sha(out_dir),
            "--canary-workers", cw,
        ]]
    if stage == "eval_beam":
        ckpt = str(out_dir / "value_train" / "best.pt")
        return [
            [
                py, str(sc / "eval_step7.py"),
                "--ckpt", ckpt,
                "--set", "seven",
                "--store", str(pre),
                "--threads", str(args.threads),
                "--decoder", "beam",
                "--beam-b", "8",
                "--beam-k", "16",
                "--value-weight", str(w),
                "--out", str(out_dir / "eval_beam" / f"seven_w{w}.jsonl"),
            ]
            for w in (0, 1)
        ]
    if stage == "identity":
        ckpt = str(out_dir / "value_train" / "best.pt")
        cmds = []
        for w in (0, 1):
            cmd = [
                py, str(sc / "identity_9v.py"),
                "--ckpt", ckpt,
                "--out", str(out_dir / "identity" / f"w{w}"),
                "--set", "seven",
                "--value-weight", str(w),
                "--threads", str(args.threads),
                "--smoke",
            ]
            if args.eval_limit > 0:
                cmd += ["--limit", str(args.eval_limit)]
            cmds.append(cmd)
        return cmds
    if stage == "r6":
        ckpt = str(_r6_ckpt(out_dir))
        cmd = [
            py, str(sc / "r6_gate.py"),
            "--incumbent", ckpt,
            "--candidate", ckpt,
            "--store", str(pre),
            "--val-split", "val_a",
            "--threads", str(args.threads),
            "--out", str(out_dir / "r6" / "result.json"),
        ]
        if args.eval_limit > 0:
            cmd += ["--val-limit", str(args.eval_limit), "--a512-limit", str(args.eval_limit)]
        return [cmd]
    raise ValueError(stage)


def _validate_cmds(cmds: list[list[str]]) -> None:
    for cmd in cmds:
        for tok in cmd:
            if tok in DISALLOWED_ARGS or Path(tok).name in ("h1", "h2", "stop_d.py"):
                raise SystemExit(f"refusing disallowed argument/target in command: {tok!r}")


def _stage_env(stage: str, threads: int) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    env["OMP_NUM_THREADS"] = str(threads)
    if stage not in GPU_STAGES:
        env.update(HIDE_GPU_ENV)
    return env


def _run_one_subproc(cmd: list[str], env: dict[str, str], log_fh, timeout_s: float) -> tuple[int, float, int]:
    log_fh.write(f"$ {shlex.join(cmd)}\n")
    log_fh.flush()
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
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

    prev_term = signal.signal(signal.SIGTERM, _on_sig)
    prev_int = signal.signal(signal.SIGINT, _on_sig)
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
        rc = 124
    else:
        rc = os.waitstatus_to_exitcode(status)
    return rc, float(ru.ru_utime + ru.ru_stime), int(ru.ru_maxrss)


def _append_stage_row(out_dir: Path, row: dict) -> None:
    with (out_dir / "stages.jsonl").open("a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def _latest_stage_rows(out_dir: Path) -> dict[str, dict]:
    latest = {}
    for row in _read_jsonl(out_dir / "stages.jsonl"):
        latest[row["stage"]] = row
    return latest


def _eval_jsonl_stats(path: Path) -> dict | None:
    rows = _read_jsonl(path)
    if not rows:
        return None
    ious = [float(r["iou"]) for r in rows]
    zeros = 0
    reasons = Counter()
    dead = Counter()
    for r in rows:
        if r["iou"] == 0.0:
            zeros += 1
            key = r.get("error") or ",".join(sorted(set(r.get("gate") or ()))) or "zero_iou"
            reasons[key] += 1
        if isinstance(r.get("dead"), dict):
            dead.update(r["dead"])
    out = {
        "n": len(rows),
        "mean_fast_iou": round(sum(ious) / len(ious), 5),
        "zero": zeros,
        "zero_reasons": dict(sorted(reasons.items())),
    }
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
    return {
        "steps": steps,
        "batch": batch,
        "samples_seen": samples_seen,
        "wall_s": round(float(wall), 3) if wall is not None else None,
        "samples_per_s": sps,
        "events": events,
    }


def _build_summary(out_dir: Path, args: argparse.Namespace) -> dict:
    latest = _latest_stage_rows(out_dir)
    stage_table = []
    scale_factor = 80000.0 / args.train
    for s in STAGES:
        row = latest.get(s)
        if row is None:
            continue
        stage_table.append({
            "stage": s,
            "exit_code": row["exit_code"],
            "wall_s": row["wall_s"],
            "cpu_s": row["cpu_s"],
            "peak_rss_kb": row["peak_rss_kb"],
            "output_bytes": row["output_bytes"],
            "est_80k_wall_s": round(row["wall_s"] * scale_factor, 1),
        })

    cmeta = _read_json(out_dir / "dataset" / "candidates_meta.json")
    manifest = _read_json(out_dir / "dataset" / "manifest.json")
    pre_meta = _read_json(out_dir / "precompute" / "precompute_meta.json")
    lab_meta = _read_json(out_dir / "labels" / "value_labels.jsonl.meta.json")
    val_meta = _read_json(out_dir / "value_pre" / "value_meta.json")

    split_counts = Counter()
    if manifest and manifest.get("per_kind"):
        for per_split in manifest["per_kind"].values():
            split_counts.update(per_split)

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
    }

    pol_info = _train_throughput(out_dir / "train" / "log.jsonl", latest["train"]["wall_s"] if "train" in latest else None)
    val_info = _train_throughput(
        out_dir / "value_train" / "log.jsonl",
        latest["value_train"]["wall_s"] if "value_train" in latest else None,
    )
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

    excluded_totals = Counter()
    if manifest and manifest.get("excluded_per_kind"):
        for reasons in manifest["excluded_per_kind"].values():
            excluded_totals.update(reasons)

    def _non_ok(meta_dict, ok_keys):
        if not meta_dict or "counts" not in meta_dict:
            return None
        return {k: v for k, v in sorted(meta_dict["counts"].items()) if k not in ok_keys}

    def _canary_misses(info):
        if not info:
            return None
        return [
            {"tag": e.get("tag"), "misses": e.get("misses"), "ok": e.get("ok")}
            for e in info["events"]
            if e.get("event") in ("canary", "canary_miss", "nan", "policy_changed", "box_overrun")
        ]

    issues = {
        "missing_kinds": cmeta.get("missing_kinds") if cmeta else None,
        "candidate_shortfall": cmeta.get("shortfall") if cmeta else None,
        "final_shortfall": manifest.get("shortfall") if manifest else None,
        "excluded_totals": dict(sorted(excluded_totals.items())) if manifest else None,
        "nf_repairs": sum(manifest.get("nf_repairs_per_kind", {}).values()) if manifest else None,
        "precompute_issues": _non_ok(pre_meta, {"ok", "positions"}),
        "train_events": _canary_misses(pol_info),
        "eval_greedy_zeros": {
            "seven": {"zero": eg_seven["zero"], "reasons": eg_seven["zero_reasons"]} if eg_seven else None,
            "val_a512": {"zero": eg_val["zero"], "reasons": eg_val["zero_reasons"]} if eg_val else None,
        },
        "labels_issues": _non_ok(lab_meta, {"programs", "labels", "ok"}),
        "value_pre_issues": _non_ok(val_meta, {"label_rows", "programs", "children"}),
        "value_train_events": _canary_misses(val_info),
        "eval_beam_issues": {
            "w0": {k: eb_w0[k] for k in ("zero", "zero_reasons", "dead") if k in eb_w0} if eb_w0 else None,
            "w1": {k: eb_w1[k] for k in ("zero", "zero_reasons", "dead") if k in eb_w1} if eb_w1 else None,
        },
        "identity_fallbacks_and_diffs": {
            tag: {
                "diff": d["counts"]["diff"],
                "greedy_diff": d["counts"]["greedy_diff"],
                "beam_diff": d["counts"]["beam_diff"],
                "scalar_fallbacks": d["counts"]["scalar_fallbacks"],
                "scalar_fallback_counts": d["counts"]["scalar_fallback_counts"],
                "vacuous": d["counts"]["vacuous"],
            }
            for tag, d in (("w0", id_w0), ("w1", id_w1))
            if d
        } or None,
        "r6_reasons": r6_res.get("reasons") if r6_res else None,
    }

    pol_end = next((e for e in reversed(pol_info["events"]) if e.get("event") == "end"), None) if pol_info else None
    val_end = next((e for e in reversed(val_info["events"]) if e.get("event") == "end"), None) if val_info else None

    metrics = {
        "train": {
            "best_val_nll_per_token": pol_end.get("best") if pol_end else None,
            "best_step": pol_end.get("best_step") if pol_end else None,
            "steps": pol_end.get("step") if pol_end else None,
        } if pol_end else None,
        "eval_greedy": {
            "seven": eg_seven,
            "val_a512": eg_val,
        } if (eg_seven or eg_val) else None,
        "value_train": {
            "best_val_mse": val_end.get("best") if val_end else None,
            "best_step": val_end.get("best_step") if val_end else None,
            "mse": val_rep.get("mse") if val_rep else None,
            "mae": val_rep.get("mae") if val_rep else None,
            "within_sibling_spearman": val_rep.get("within_sibling_spearman") if val_rep else None,
            "top1_by_class": val_rep.get("top1_by_class") if val_rep else None,
        } if (val_end or val_rep) else None,
        "eval_beam": {
            "w0": eb_w0,
            "w1": eb_w1,
        } if (eb_w0 or eb_w1) else None,
        "identity": {
            "w0": {"verdict": id_w0["verdict"], "scalar_ops": id_w0["counts"]["scalar_ops"]} if id_w0 else None,
            "w1": {"verdict": id_w1["verdict"], "scalar_ops": id_w1["counts"]["scalar_ops"]} if id_w1 else None,
        } if (id_w0 or id_w1) else None,
        "r6": {
            "verdict": r6_res.get("verdict"),
            "incumbent": r6_res.get("incumbent"),
            "candidate": r6_res.get("candidate"),
        } if r6_res else None,
    }

    return {
        "note": "practice run, never a result",
        "preset": args.preset,
        "device": args.device,
        "workers": args.workers,
        "threads": args.threads,
        "samples": args.samples,
        "value_samples": args.value_samples,
        "scale_up_note": (
            f"Estimate only: linear scaling in --train programs (x{scale_factor:.2f} from {args.train} to 80000). "
            "Training scales with --samples and fixed/capped eval sets do not scale past their cap."
        ),
        "scale_up_est_80k_total_wall_s": round(sum(r["est_80k_wall_s"] for r in stage_table), 1),
        "stages": stage_table,
        "counts": counts,
        "training_throughput": training_throughput,
        "issues": issues,
        "practice_run_never_a_result": metrics,
        "clean_weights": {"ran": False, "deleted": []},
    }


def _render_summary_md(summary: dict) -> str:
    lines = [
        "# Step-7 Rehearsal Summary",
        "",
        f"Preset: `{summary['preset']}` | Device: `{summary['device']}` | Workers: `{summary['workers']}` | "
        f"Threads: `{summary['threads']}`",
        "",
        "## Stages and 80,000-program linear estimate",
        "",
        f"*{summary['scale_up_note']}*",
        "",
        "| Stage | Exit | Wall (s) | CPU (s) | Peak RSS (MB) | Output (bytes) | Est 80k Wall (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["stages"]:
        rss_mb = r["peak_rss_kb"] / 1024.0
        lines.append(
            f"| {r['stage']} | {r['exit_code']} | {r['wall_s']:.2f} | {r['cpu_s']:.2f} | {rss_mb:.1f} | "
            f"{r['output_bytes']} | {r['est_80k_wall_s']:.1f} |"
        )
    lines.append(f"\nEstimated total wall time at 80,000 programs (linear estimate): "
                 f"**{summary['scale_up_est_80k_total_wall_s']:.1f} s**")
    lines.extend(["", "## Programs, positions, and value rows", ""])
    lines.append("```json\n" + json.dumps(summary["counts"], indent=2, sort_keys=True) + "\n```")
    lines.extend(["", "## Training throughput (samples/s)", ""])
    lines.append("```json\n" + json.dumps(summary["training_throughput"], indent=2, sort_keys=True) + "\n```")
    lines.extend(["", "## Errors, shortfalls, and fallbacks", ""])
    lines.append("```json\n" + json.dumps(summary["issues"], indent=2, sort_keys=True) + "\n```")
    lines.extend(["", "## practice run, never a result", ""])
    lines.append("```json\n" + json.dumps(summary["practice_run_never_a_result"], indent=2, sort_keys=True) + "\n```")
    cw = summary["clean_weights"]
    if cw["ran"]:
        lines.extend(["", "## Clean weights", ""])
        if cw["deleted"]:
            for item in cw["deleted"]:
                lines.append(f"- `{item['path']}`: sha256 `{item['sha256']}` ({item['bytes']} bytes, deleted)")
        else:
            lines.append("- No `*.pt` files found under output directory.")
    lines.append("")
    return "\n".join(lines)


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
    t0 = time.time()
    c0 = time.process_time()
    start_ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    log_path = out_dir / "logs" / "summary.log"
    summary = _build_summary(out_dir, args)
    _write_summary(out_dir, summary)
    log_path.write_text(f"wrote {out_dir / 'summary.json'} and {out_dir / 'summary.md'}\n")
    end_ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    _append_stage_row(out_dir, {
        "stage": "summary",
        "command": "summary",
        "exit_code": 0,
        "wall_s": round(time.time() - t0, 3),
        "cpu_s": round(time.process_time() - c0, 3),
        "peak_rss_kb": 0,
        "output_bytes": _output_bytes(out_dir, "summary"),
        "start_time": start_ts,
        "end_time": end_ts,
        "git_commit": git_sha,
    })


def _fail_with_tail(stage: str, rc: int, log_path: Path) -> None:
    tail = log_path.read_text(errors="replace").splitlines()[-30:] if log_path.is_file() else []
    msg = [f"stage {stage!r} failed with exit code {rc} (last {len(tail)} lines of {log_path}):"]
    msg.extend(tail)
    print("\n".join(msg), file=sys.stderr, flush=True)
    raise SystemExit(rc if rc > 0 else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, required=True)
    ap.add_argument("--preset", required=True)
    ap.add_argument("--samples", type=int, required=True)
    ap.add_argument("--value-samples", type=int, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--from", dest="from_stage", default=None, choices=STAGES)
    ap.add_argument("--to", dest="to_stage", default=None, choices=STAGES)
    ap.add_argument("--clean-weights", action="store_true")
    ap.add_argument("--timeout", action="append", default=[],
                    help="override stage timeout in seconds (SECONDS or STAGE=SECONDS)")
    args = ap.parse_args(argv)

    if args.train < 1 or args.samples < 1 or args.value_samples < 1:
        raise SystemExit("--train, --samples and --value-samples must be >= 1")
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
        already_ok = (
            args.from_stage is None
            and not (stage == "summary" and ran_any)
            and stage in latest
            and latest[stage]["exit_code"] == 0
            and _outputs_present(out_dir, stage)
        )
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
        start_ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        t0 = time.time()
        deadline = t0 + timeouts[stage]
        rc, cpu_s, max_rss = 0, 0.0, 0
        print(f"[run] {stage}", flush=True)
        with log_path.open("w") as log_fh:
            for cmd in cmds:
                rem = max(0.001, deadline - time.time())
                rc, c_s, rss = _run_one_subproc(cmd, env, log_fh, rem)
                cpu_s += c_s
                max_rss = max(max_rss, rss)
                if rc != 0:
                    break
        end_ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        row = {
            "stage": stage,
            "command": " && ".join(shlex.join(c) for c in cmds),
            "exit_code": rc,
            "wall_s": round(time.time() - t0, 3),
            "cpu_s": round(cpu_s, 3),
            "peak_rss_kb": max_rss,
            "output_bytes": _output_bytes(out_dir, stage),
            "start_time": start_ts,
            "end_time": end_ts,
            "git_commit": git_sha,
        }
        _append_stage_row(out_dir, row)
        if rc != 0:
            _fail_with_tail(stage, rc, log_path)

    if args.clean_weights and to_idx >= STAGES.index("summary"):
        deleted = _clean_weights(out_dir)
        summary = _read_json(out_dir / "summary.json") or _build_summary(out_dir, args)
        summary["clean_weights"] = {"ran": True, "deleted": deleted}
        _write_summary(out_dir, summary)


if __name__ == "__main__":
    main()
