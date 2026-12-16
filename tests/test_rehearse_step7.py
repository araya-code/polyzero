"""Tests for scripts/ops/rehearse_step7.py using fake subprocess scripts (no real training)."""
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.ops import rehearse_step7  # noqa: E402

FAKE_DRIVER = r"""
import hashlib, json, os, sys
from pathlib import Path

script = Path(__file__).name
argv = sys.argv[1:]
calls_file = Path(os.environ["REHEARSE_CALLS_FILE"])
with calls_file.open("a") as fh:
    fh.write(json.dumps({
        "script": script,
        "argv": argv,
        "env": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES"),
            "ROCR_VISIBLE_DEVICES": os.environ.get("ROCR_VISIBLE_DEVICES"),
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        },
    }) + "\n")

fail_on = os.environ.get("REHEARSE_FAIL_SCRIPT", "")
if fail_on and (script == fail_on or f"{script}:{argv[0]}" == fail_on):
    for i in range(1, 41):
        print(f"log line {i:02d}")
    raise SystemExit(7)

sleep_on = os.environ.get("REHEARSE_SLEEP_SCRIPT", "")
if sleep_on and script == sleep_on:
    import time
    time.sleep(5)

def arg(flag, default=None):
    if flag in argv:
        return argv[argv.index(flag) + 1]
    return default

tag = os.environ.get("REHEARSE_RUN_TAG", "run1")

if script == "build_dataset_v0.py" and argv[0] == "candidates":
    out = Path(arg("--out"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "candidates.jsonl").write_text('{"ok": true}\n')
    (out / "canaries.jsonl").write_text('{"canary": "good"}\n')
    sha = hashlib.sha256((out / "canaries.jsonl").read_bytes()).hexdigest()
    (out / "candidates_meta.json").write_text(json.dumps({
        "total": 100, "missing_kinds": ["cottage"], "shortfall": {}, "canaries_sha256": sha,
    }))
elif script == "build_dataset_v0.py" and argv[0] == "final":
    out = Path(arg("--out"))
    (out / "programs.jsonl").write_text('{"split": "train"}\n{"split": "val_a"}\n')
    sha = hashlib.sha256((out / "canaries.jsonl").read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps({
        "programs": 90,
        "canaries_sha256": sha,
        "per_kind": {"pine_tree": {"train": 80, "val_a": 10}},
        "excluded_per_kind": {"pine_tree": {"gate:min_tris": 2}},
        "nf_repairs_per_kind": {"pine_tree": 3},
        "shortfall": {},
    }))
elif script == "precompute_step7.py":
    out = Path(arg("--out"))
    assert not out.exists()
    out.mkdir(parents=True)
    (out / "index.jsonl").write_text('{"id": "p0"}\n')
    (out / "precompute_meta.json").write_text(json.dumps({
        "rows": 90, "counts": {"ok": 90, "positions": 450}, "tag": tag,
    }))
elif script == "train_step7.py":
    out = Path(arg("--out"))
    assert not out.exists()
    out.mkdir(parents=True)
    (out / "best.pt").write_bytes(b"policy-weights-" + tag.encode())
    (out / "last.pt").write_bytes(b"policy-last-" + tag.encode())
    (out / "log.jsonl").write_text(
        json.dumps({"event": "start", "batch": 16, "samples": 200}) + "\n"
        + json.dumps({"event": "eval", "step": 10, "val_nll_per_token": 1.23, "best": True}) + "\n"
        + json.dumps({"event": "end", "step": 10, "best": 1.23, "best_step": 10, "wall": 2.0}) + "\n"
    )
elif script == "eval_step7.py":
    out = Path(arg("--out"))
    assert not out.exists()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "name": "ex0", "iou": 0.5, "gate": [], "error": None, "dead": {"max_tokens": 1} if arg("--decoder") == "beam" else None,
    }) + "\n")
elif script == "value_labels.py":
    out = Path(arg("--out"))
    assert not out.exists()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('{"name": "p0"}\n')
    Path(str(out) + ".meta.json").write_text(json.dumps({
        "rows": 90, "counts": {"programs": 90, "labels": 180, "ok": 175, "error:Zero": 5},
    }))
elif script == "value_precompute_step7.py":
    out = Path(arg("--out"))
    assert not out.exists()
    out.mkdir(parents=True)
    (out / "index.jsonl").write_text('{"id": "v0"}\n')
    (out / "value_meta.json").write_text(json.dumps({
        "counts": {"label_rows": 180, "programs": 90, "children": 175, "no_child:Zero": 5},
        "skipped": {"p1": {"split": "train", "reason": "error:Test"}},
    }))
elif script == "train_value_step7.py":
    out = Path(arg("--out"))
    assert not out.exists()
    out.mkdir(parents=True)
    (out / "best.pt").write_bytes(b"value-weights-" + tag.encode())
    (out / "report_val.json").write_text(json.dumps({
        "mse": 0.04, "mae": 0.15, "within_sibling_spearman": 0.7, "top1_by_class": {"pose": {"acc": 0.8, "groups": 5}},
    }))
    (out / "log.jsonl").write_text(
        json.dumps({"event": "start", "batch": 16, "samples": 100}) + "\n"
        + json.dumps({"event": "end", "step": 5, "best": 0.04, "best_step": 5}) + "\n"
    )
elif script == "identity_9v.py":
    out = Path(arg("--out"))
    assert not out.exists()
    out.mkdir(parents=True)
    (out / "rows.jsonl").write_text("")
    (out / "summary.json").write_text(json.dumps({
        "verdict": "SMOKE_PASS",
        "counts": {"diff": 0, "greedy_diff": 0, "beam_diff": 0, "scalar_ops": 12,
                   "scalar_fallbacks": 1, "scalar_fallback_counts": {"apply_fallback:test": 1}, "vacuous": False},
    }))
elif script == "r6_gate.py":
    out = Path(arg("--out"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"verdict": "PASS", "reasons": [], "incumbent": {"nll": 1.2}, "candidate": {"nll": 1.2}}))
"""


def _install_fake_scripts(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    fake_root = tmp_path / "repo"
    sc = fake_root / "scripts"
    sc.mkdir(parents=True)
    for name in (
        "build_dataset_v0.py",
        "precompute_step7.py",
        "train_step7.py",
        "eval_step7.py",
        "value_labels.py",
        "value_precompute_step7.py",
        "train_value_step7.py",
        "identity_9v.py",
        "r6_gate.py",
    ):
        (sc / name).write_text(FAKE_DRIVER)
    calls = tmp_path / "calls.jsonl"
    monkeypatch.setattr(rehearse_step7, "ROOT", fake_root)
    monkeypatch.setenv("REHEARSE_CALLS_FILE", str(calls))
    return fake_root, calls


def _base_args(out_dir: Path, *extra: str) -> list[str]:
    return [
        "--out", str(out_dir),
        "--train", "90",
        "--preset", "nano5",
        "--samples", "256",
        "--value-samples", "256",
        "--workers", "4",
        "--threads", "2",
        "--device", "cuda",
        *extra,
    ]


def test_full_order_gpu_isolation_and_summary(tmp_path, monkeypatch):
    _, calls_path = _install_fake_scripts(tmp_path, monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0")
    out_dir = tmp_path / "out"

    rehearse_step7.main(_base_args(out_dir))

    stage_rows = [json.loads(x) for x in (out_dir / "stages.jsonl").read_text().splitlines()]
    assert [r["stage"] for r in stage_rows] == list(rehearse_step7.STAGES)
    assert all(r["exit_code"] == 0 for r in stage_rows)
    for r in stage_rows:
        assert (out_dir / "logs" / f"{r['stage']}.log").is_file()
        assert {"command", "exit_code", "wall_s", "cpu_s", "peak_rss_kb", "output_bytes",
                "start_time", "end_time", "git_commit"} <= set(r)

    calls = [json.loads(x) for x in calls_path.read_text().splitlines()]
    assert [(c["script"], c["argv"][0] if c["script"] == "build_dataset_v0.py" else None) for c in calls] == [
        ("build_dataset_v0.py", "candidates"),
        ("build_dataset_v0.py", "final"),
        ("precompute_step7.py", None),
        ("train_step7.py", None),
        ("eval_step7.py", None),
        ("eval_step7.py", None),
        ("value_labels.py", None),
        ("value_precompute_step7.py", None),
        ("train_value_step7.py", None),
        ("eval_step7.py", None),
        ("eval_step7.py", None),
        ("identity_9v.py", None),
        ("identity_9v.py", None),
        ("r6_gate.py", None),
    ]

    # GPU visible ONLY for train_step7.py and train_value_step7.py; all get PYTHONHASHSEED=0 and OMP_NUM_THREADS=2.
    for c in calls:
        assert c["env"]["PYTHONHASHSEED"] == "0"
        pool = {"build_dataset_v0.py", "precompute_step7.py", "value_labels.py", "value_precompute_step7.py"}
        assert c["env"]["OMP_NUM_THREADS"] == ("1" if c["script"] in pool else "2")
        if c["script"] in ("train_step7.py", "train_value_step7.py"):
            assert c["env"]["CUDA_VISIBLE_DEVICES"] == "0"
            assert c["env"]["HIP_VISIBLE_DEVICES"] == "0"
            assert c["env"]["ROCR_VISIBLE_DEVICES"] == "0"
        else:
            assert c["env"]["CUDA_VISIBLE_DEVICES"] == ""
            assert c["env"]["HIP_VISIBLE_DEVICES"] == ""
            assert c["env"]["ROCR_VISIBLE_DEVICES"] == ""

    # Verify key stage flags: bf16 on cuda for train_step7, eval sets, beam B=8 K=16 weights 0/1, identity --smoke.
    train_call = next(c for c in calls if c["script"] == "train_step7.py")
    assert "--bf16" in train_call["argv"]
    greedy_calls = [c for c in calls if c["script"] == "eval_step7.py" and "greedy" in c["argv"]]
    assert [c["argv"][c["argv"].index("--set") + 1] for c in greedy_calls] == ["seven", "val_a512"]
    beam_calls = [c for c in calls if c["script"] == "eval_step7.py" and "beam" in c["argv"]]
    assert [c["argv"][c["argv"].index("--value-weight") + 1] for c in beam_calls] == ["0", "1"]
    id_calls = [c for c in calls if c["script"] == "identity_9v.py"]
    assert all("--smoke" in c["argv"] for c in id_calls)
    assert [c["argv"][c["argv"].index("--value-weight") + 1] for c in id_calls] == ["0", "1"]

    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["note"] == "practice run, never a result"
    assert summary["counts"]["programs"] == 90
    assert summary["counts"]["positions"] == 450
    assert summary["counts"]["value_label_rows"] == 180
    assert summary["counts"]["value_skipped"] == 1
    assert summary["issues"]["value_pre_skipped"] == 1
    assert summary["clean_tree_stages"] == ["train", "value_train"]
    assert "--from STAGE" in summary["from_behavior"]
    assert summary["training_throughput"]["policy"]["samples_per_s"] == 80.0
    assert summary["issues"]["identity_fallbacks_and_diffs"]["w0"]["scalar_fallbacks"] == 1
    assert summary["stages"][0]["est_80k_wall_s"] == pytest.approx(summary["stages"][0]["wall_s"] * 80000 / 90, abs=0.2)
    md = (out_dir / "summary.md").read_text()
    assert "practice run, never a result" in md
    assert "estimate" in md.lower()


def test_cpu_train_omits_bf16_and_eval_limit_passed(tmp_path, monkeypatch):
    _, calls_path = _install_fake_scripts(tmp_path, monkeypatch)
    out_dir = tmp_path / "out"
    rehearse_step7.main(_base_args(out_dir, "--device", "cpu", "--eval-limit", "3"))
    calls = [json.loads(x) for x in calls_path.read_text().splitlines()]
    train_call = next(c for c in calls if c["script"] == "train_step7.py")
    assert "--bf16" not in train_call["argv"]
    assert train_call["argv"][train_call["argv"].index("--device") + 1] == "cpu"
    for id_call in [c for c in calls if c["script"] == "identity_9v.py"]:
        assert id_call["argv"][id_call["argv"].index("--limit") + 1] == "3"
    r6_call = next(c for c in calls if c["script"] == "r6_gate.py")
    assert r6_call["argv"][r6_call["argv"].index("--val-limit") + 1] == "3"
    assert r6_call["argv"][r6_call["argv"].index("--a512-limit") + 1] == "3"


def test_stop_on_failure_with_log_tail_and_skip_on_rerun(tmp_path, monkeypatch, capsys):
    _, calls_path = _install_fake_scripts(tmp_path, monkeypatch)
    out_dir = tmp_path / "out"
    monkeypatch.setenv("REHEARSE_FAIL_SCRIPT", "train_step7.py")

    with pytest.raises(SystemExit) as exc:
        rehearse_step7.main(_base_args(out_dir))
    assert exc.value.code == 7

    err = capsys.readouterr().err
    assert "log line 40" in err
    assert "log line 11" in err
    assert "log line 10" not in err

    calls = [json.loads(x) for x in calls_path.read_text().splitlines()]
    assert [c["script"] for c in calls] == [
        "build_dataset_v0.py",
        "build_dataset_v0.py",
        "precompute_step7.py",
        "train_step7.py",
    ]
    assert not (out_dir / "eval_greedy").exists()

    # Re-run without --from: finished stages 1..3 are skipped, resumes at train_step7.
    calls_path.unlink()
    monkeypatch.delenv("REHEARSE_FAIL_SCRIPT")
    rehearse_step7.main(_base_args(out_dir))
    resumed_calls = [json.loads(x) for x in calls_path.read_text().splitlines()]
    scripts = [c["script"] for c in resumed_calls]
    assert "build_dataset_v0.py" not in scripts
    assert "precompute_step7.py" not in scripts
    assert scripts[0] == "train_step7.py"
    assert (out_dir / "summary.json").is_file()


def test_from_moves_old_output_aside(tmp_path, monkeypatch):
    _install_fake_scripts(tmp_path, monkeypatch)
    out_dir = tmp_path / "out"
    rehearse_step7.main(_base_args(out_dir, "--to", "train"))
    assert json.loads((out_dir / "precompute" / "precompute_meta.json").read_text())["tag"] == "run1"
    assert (out_dir / "train" / "best.pt").read_bytes() == b"policy-weights-run1"

    monkeypatch.setenv("REHEARSE_RUN_TAG", "run2")
    rehearse_step7.main(_base_args(out_dir, "--from", "precompute", "--to", "train"))
    assert (out_dir / "precompute.old-1" / "precompute_meta.json").is_file()
    assert json.loads((out_dir / "precompute.old-1" / "precompute_meta.json").read_text())["tag"] == "run1"
    assert json.loads((out_dir / "precompute" / "precompute_meta.json").read_text())["tag"] == "run2"
    assert (out_dir / "train.old-1" / "best.pt").read_bytes() == b"policy-weights-run1"
    assert (out_dir / "train" / "best.pt").read_bytes() == b"policy-weights-run2"
    assert (out_dir / "logs" / "precompute.old-1.log").is_file()

    monkeypatch.setenv("REHEARSE_RUN_TAG", "run3")
    rehearse_step7.main(_base_args(out_dir, "--from", "precompute", "--to", "precompute"))
    assert (out_dir / "precompute.old-2").is_dir()
    assert json.loads((out_dir / "precompute" / "precompute_meta.json").read_text())["tag"] == "run3"


def test_refuses_targets_dir(tmp_path, monkeypatch):
    _, calls_path = _install_fake_scripts(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    targets_dir = tmp_path / "targets"
    targets_dir.mkdir()
    link = tmp_path / "safe_name"
    link.symlink_to(targets_dir / "sub")

    for bad in ("targets", "targets/practice", str(targets_dir / "h1"), str(link)):
        with pytest.raises(SystemExit) as exc:
            rehearse_step7.main(_base_args(Path(bad)))
        assert exc.value.code != 0
    assert not calls_path.exists()


def test_clean_weights_deletes_only_real_pt_and_skips_symlinks(tmp_path, monkeypatch, capsys):
    _install_fake_scripts(tmp_path, monkeypatch)
    out_dir = tmp_path / "out"
    rehearse_step7.main(_base_args(out_dir, "--to", "r6"))

    outside = tmp_path / "outside"
    outside.mkdir()
    outside_pt = outside / "keep.pt"
    outside_pt.write_bytes(b"outside-secret")
    outside_sub = outside / "sub"
    outside_sub.mkdir()
    outside_sub_pt = outside_sub / "keep2.pt"
    outside_sub_pt.write_bytes(b"outside-sub-secret")

    (out_dir / "link.pt").symlink_to(outside_pt)
    (out_dir / "link_dir").symlink_to(outside_sub)
    (out_dir / "keep.txt").write_text("not a pt file")

    pol_sha = hashlib.sha256((out_dir / "train" / "best.pt").read_bytes()).hexdigest()
    val_sha = hashlib.sha256((out_dir / "value_train" / "best.pt").read_bytes()).hexdigest()

    rehearse_step7.main(_base_args(out_dir, "--from", "summary", "--clean-weights"))
    stdout = capsys.readouterr().out

    assert not (out_dir / "train" / "best.pt").exists()
    assert not (out_dir / "train" / "last.pt").exists()
    assert not (out_dir / "value_train" / "best.pt").exists()
    assert (out_dir / "keep.txt").exists()
    assert outside_pt.read_bytes() == b"outside-secret"
    assert outside_sub_pt.read_bytes() == b"outside-sub-secret"
    assert pol_sha in stdout and val_sha in stdout

    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["clean_weights"]["ran"] is True
    deleted_paths = {item["path"]: item["sha256"] for item in summary["clean_weights"]["deleted"]}
    assert deleted_paths["train/best.pt"] == pol_sha
    assert deleted_paths["value_train/best.pt"] == val_sha
    assert "link.pt" not in deleted_paths
    assert pol_sha in (out_dir / "summary.md").read_text()


def test_timeout_kills_stage(tmp_path, monkeypatch, capsys):
    _install_fake_scripts(tmp_path, monkeypatch)
    out_dir = tmp_path / "out"
    monkeypatch.setenv("REHEARSE_SLEEP_SCRIPT", "precompute_step7.py")
    with pytest.raises(SystemExit) as exc:
        rehearse_step7.main(_base_args(out_dir, "--timeout", "precompute=0.2"))
    assert exc.value.code == 124
    assert "TIMEOUT" in capsys.readouterr().err


def test_non_multiple_of_batch_refused(tmp_path, monkeypatch):
    _, calls_path = _install_fake_scripts(tmp_path, monkeypatch)
    for flag in ("--samples", "--value-samples"):
        args = _base_args(tmp_path / "out")
        args[args.index(flag) + 1] = "200"
        with pytest.raises(SystemExit) as exc:
            rehearse_step7.main(args)
        assert exc.value.code != 0
    assert not calls_path.exists()


def test_generated_commands_match_real_parsers(tmp_path, monkeypatch):
    import argparse
    import importlib

    out_dir = tmp_path / "out"
    ds = out_dir / "dataset"
    ds.mkdir(parents=True)
    (ds / "canaries.jsonl").write_text('{"canary": "good"}\n')
    sha = hashlib.sha256((ds / "canaries.jsonl").read_bytes()).hexdigest()
    (ds / "manifest.json").write_text(json.dumps({"canaries_sha256": sha}))

    ns = argparse.Namespace(
        train=90, held=24, plain_probe=16, kinds=["shield", "rock_cluster"], preset="nano5", samples=2048, value_samples=1024,
        workers=3, threads=2, device="cpu", eval_limit=3, judge_hidden="native",
    )

    class _Parsed(BaseException):
        pass

    orig_parse = argparse.ArgumentParser.parse_args

    def _capture_parse(self, args=None, namespace=None):
        orig_parse(self, args=args, namespace=namespace)
        raise _Parsed()

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", _capture_parse)
    module_map = {
        "build_dataset_v0.py": "scripts.build_dataset_v0",
        "precompute_step7.py": "scripts.precompute_step7",
        "train_step7.py": "scripts.train_step7",
        "eval_step7.py": "scripts.eval_step7",
        "value_labels.py": "scripts.value_labels",
        "value_precompute_step7.py": "scripts.value_precompute_step7",
        "train_value_step7.py": "scripts.train_value_step7",
        "identity_9v.py": "scripts.identity_9v",
        "r6_gate.py": "scripts.r6_gate",
    }

    checked = 0
    for stage in rehearse_step7.STAGES:
        if stage == "summary":
            continue
        for cmd in rehearse_step7._stage_commands(stage, out_dir, ns):
            if stage == "candidates":
                assert cmd[cmd.index("--judge-hidden") + 1] == "native"
            script_name = Path(cmd[1]).name
            mod = importlib.import_module(module_map[script_name])
            monkeypatch.setattr(sys, "argv", cmd[1:])
            with pytest.raises(_Parsed):
                mod.main()
            checked += 1
    assert checked == 14
