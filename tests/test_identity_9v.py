"""Tests for scripts/identity_9v.py (9(v) identity check)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.kernel import scalar_arm  # noqa: E402
from polyzero.model import decode_v1  # noqa: E402
from polyzero.model.brain_v1 import BrainV1, make  # noqa: E402
from polyzero.model.provenance import sha256  # noqa: E402
from polyzero.model.samples import collate, program_samples  # noqa: E402
from scripts import identity_9v  # noqa: E402

CFG = load_config()


@pytest.fixture(scope="module")
def overfit_ckpt(tmp_path_factory):
    """Tiny BrainV1 overfit on examples/barrel.yaml so greedy & beam finish with native_ops > 0."""
    torch.manual_seed(0)
    prog = ir.load(ROOT / "examples" / "barrel.yaml")
    samples, _ = program_samples(prog, CFG)
    model = BrainV1(CFG, d=64, layers=2, heads=4)
    b, y, masks = collate(samples)
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(180):
        opt.zero_grad()
        model.loss(b, y, masks)["total"].backward()
        opt.step()
    model.eval()
    ckpt = tmp_path_factory.mktemp("ckpt") / "overfit.pt"
    torch.save({"model": model.state_dict(), "step": 180, "preset": "tiny64", "usable": True}, ckpt)
    return ckpt, sha256(ckpt)


@pytest.fixture(scope="module")
def real_nano5_ckpt(tmp_path_factory):
    """Unpatched nano5 checkpoint for testing usable-check / sha / refusal paths."""
    torch.manual_seed(0)
    model = make("nano5", CFG)
    ckpt = tmp_path_factory.mktemp("nano5") / "best.pt"
    torch.save({"model": model.state_dict(), "step": 1, "preset": "nano5", "usable": True}, ckpt)
    return ckpt, sha256(ckpt)


def _patch_overfit_make(monkeypatch):
    def _make(preset, cfg, table=None):
        if preset == "tiny64":
            return BrainV1(cfg, d=64, layers=2, heads=4, table=table)
        return make(preset, cfg, table=table)

    monkeypatch.setattr(identity_9v, "make", _make)


def _write_eval_jsonl(path, ckpt_sha, rows):
    path.write_text("".join(json.dumps({**r, "ckpt_sha256": ckpt_sha}) + "\n" for r in rows))
    return path


def _m1v2_rows(n_built, total=45):
    return [
        {"name": f"m_{i:02d}", "set": "m1v2", "parts": 2 if i < n_built else None,
         "error": None if i < n_built else "max_tokens"}
        for i in range(total)
    ]


def test_pass_with_usable_check_and_reporting_order(tmp_path, monkeypatch, capsys, overfit_ckpt):
    ckpt, ckpt_sha = overfit_ckpt
    _patch_overfit_make(monkeypatch)
    monkeypatch.setattr(identity_9v, "require_clean", lambda: None)
    monkeypatch.setattr(identity_9v, "_load_programs",
                        lambda set_name, limit=0: [("barrel", ir.load(ROOT / "examples" / "barrel.yaml"))])

    eval_val = _write_eval_jsonl(tmp_path / "val.jsonl", ckpt_sha, [
        {"name": "v0", "set": "val_a512", "iou": 0.50},
        {"name": "v1", "set": "val_a512", "iou": 0.70},
    ])
    eval_m1v2 = _write_eval_jsonl(tmp_path / "m1v2.jsonl", ckpt_sha, _m1v2_rows(40))
    out = tmp_path / "run_pass"

    rc = identity_9v.main([
        "--ckpt", str(ckpt), "--out", str(out),
        "--b", "2", "--k", "2", "--threads", "2",
        "--eval-rows", str(eval_val), "--eval-m1v2", str(eval_m1v2),
    ])
    assert rc == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 2
    assert list(lines[0].keys()) == ["usable"]
    assert lines[0]["usable"]["ok"] is True

    summary = json.loads((out / "summary.json").read_text())
    assert summary["verdict"] == "PASS"
    assert summary["smoke"] is False
    assert summary["usable"]["ok"] is True
    assert summary["usable"]["m1v2_built"] == 40
    assert summary["usable"]["val_a_fast_iou"] == 0.6
    assert summary["counts"]["rows"] == 2
    assert summary["counts"]["equal"] == 2
    assert summary["counts"]["diff"] == 0
    assert summary["counts"]["scalar_ops"] > 0
    assert summary["counts"]["scalar_fallbacks"] == 0
    assert summary["counts"]["vacuous"] is False

    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    assert [r["decoder"] for r in rows] == ["greedy", "beam"]
    for row in rows:
        assert row["name"] == "barrel"
        assert row["equal"] is True
        assert row["first_difference"] is None
        assert row["n_finished"] >= 1
        assert row["scalar_ops"] > 0
        assert row["scalar_fallbacks"] == 0


def test_planted_vertex_1ulp_difference_fails(tmp_path, monkeypatch, overfit_ckpt):
    ckpt, _ = overfit_ckpt
    _patch_overfit_make(monkeypatch)
    orig_build = identity_9v.build

    def perturbed_build(program, cfg, cache=None, *, native=None, prefix=None):
        parts = orig_build(program, cfg, cache, native=native, prefix=prefix)
        if native is not None and parts:
            parts[0].mesh.verts[0, 0] = np.nextafter(parts[0].mesh.verts[0, 0], math.inf)
        return parts

    monkeypatch.setattr(identity_9v, "build", perturbed_build)
    out = tmp_path / "run_1ulp_mesh"

    rc = identity_9v.main([
        "--ckpt", str(ckpt), "--out", str(out), "--set", "seven", "--limit", "1",
        "--b", "2", "--k", "2", "--threads", "2", "--smoke",
    ])
    assert rc == 6
    summary = json.loads((out / "summary.json").read_text())
    assert summary["verdict"] == "SMOKE_FAIL"
    assert summary["counts"]["diff"] == 2
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    for row in rows:
        assert row["equal"] is False
        assert row["first_difference"] == {
            "field": "verts", "index": 0, "part_index": 0, "vertex_index": 0,
        }


def test_planted_scalar_arm_1ulp_difference_fails(tmp_path, monkeypatch, overfit_ckpt):
    ckpt, _ = overfit_ckpt
    _patch_overfit_make(monkeypatch)
    orig_export = scalar_arm.Arm._export

    def perturbed_export(self, m):
        mesh = orig_export(self, m)
        mesh.verts[0, 0] = np.nextafter(mesh.verts[0, 0], math.inf)
        return mesh

    monkeypatch.setattr(scalar_arm.Arm, "_export", perturbed_export)
    out = tmp_path / "run_1ulp_arm"

    rc = identity_9v.main([
        "--ckpt", str(ckpt), "--out", str(out), "--set", "seven", "--limit", "1",
        "--b", "2", "--k", "2", "--threads", "2", "--smoke",
    ])
    assert rc == 6
    summary = json.loads((out / "summary.json").read_text())
    assert summary["verdict"] == "SMOKE_FAIL"
    assert summary["counts"]["diff"] >= 1
    assert summary["first_failure"]["first_difference"]["field"] in ("logp", "verts")


def test_planted_logp_1ulp_and_value_weight_checks(tmp_path, monkeypatch, overfit_ckpt):
    ckpt, _ = overfit_ckpt
    _patch_overfit_make(monkeypatch)
    val_ckpt = tmp_path / "overfit_value.pt"
    z = torch.load(ckpt, map_location="cpu", weights_only=False)
    torch.save({**z, "stage": "value"}, val_ckpt)

    # A beam stub without value_weight -> non-zero weight must fail clearly.
    monkeypatch.setattr(
        decode_v1, "beam",
        lambda model, tgt, cfg, B=8, K=16, t=None, max_tokens=600, native="scalar": None,
    )
    with pytest.raises(SystemExit, match="value_weight"):
        identity_9v.main([
            "--ckpt", str(val_ckpt), "--out", str(tmp_path / "vw_err"),
            "--set", "seven", "--limit", "1", "--value-weight", "1.0", "--smoke",
        ])

    # Simulate beam_value returning (score, logp, V, tokens, program) and verify 1-ulp V / logp detection.
    prog = ir.load(ROOT / "examples" / "barrel.yaml")
    _, tokens = program_samples(prog, CFG)
    calls = []

    def fake_beam(model, tgt, cfg, B=8, K=16, t=None, max_tokens=600, native="scalar", value_weight=0.0):
        calls.append((B, K, native, value_weight))
        bc = None if native is None else identity_9v.decode_v1.BuildCache(cfg, prefix=True, native=native)
        if bc is not None:
            bc.native.counts["native_ops"] += 1
        v = 0.75 if native is None else np.nextafter(0.75, math.inf)
        fin = [(-1.0 + value_weight * v, -1.0, float(v), tokens, prog)] if B > 1 else [(-1.0, tokens, prog)]
        return decode_v1.BeamResult(fin, {}, [], None, {})

    monkeypatch.setattr(decode_v1, "beam", fake_beam)
    out = tmp_path / "vw_diff"
    rc = identity_9v.main([
        "--ckpt", str(val_ckpt), "--out", str(out), "--set", "seven", "--limit", "1",
        "--b", "2", "--k", "2", "--value-weight", "1.0", "--threads", "2", "--smoke",
    ])
    assert rc == 6
    assert any(vw == 1.0 for _, _, _, vw in calls)
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    assert rows[0]["decoder"] == "greedy" and rows[0]["equal"] is True
    assert rows[1]["decoder"] == "beam" and rows[1]["equal"] is False
    assert rows[1]["first_difference"]["field"] == "V"
    assert rows[1]["first_difference"]["index"] == 0

    # Also check 1-ulp logp difference when V/score match (or are absent).
    def fake_beam_logp(model, tgt, cfg, B=8, K=16, t=None, max_tokens=600, native="scalar", value_weight=0.0):
        bc = None if native is None else identity_9v.decode_v1.BuildCache(cfg, prefix=True, native=native)
        if bc is not None:
            bc.native.counts["native_ops"] += 1
        lp = -1.0 if native is None else math.nextafter(-1.0, math.inf)
        return decode_v1.BeamResult([(lp, tokens, prog)], {}, [], None, {})

    monkeypatch.setattr(decode_v1, "beam", fake_beam_logp)
    out2 = tmp_path / "lp_diff"
    rc2 = identity_9v.main([
        "--ckpt", str(ckpt), "--out", str(out2), "--set", "seven", "--limit", "1",
        "--b", "2", "--k", "2", "--threads", "2", "--smoke",
    ])
    assert rc2 == 6
    rows2 = [json.loads(x) for x in (out2 / "rows.jsonl").read_text().splitlines()]
    assert rows2[0]["first_difference"]["field"] == "logp"
    assert rows2[0]["first_difference"]["index"] == 0


def test_zero_scalar_ops_fails_and_fallbacks_counted(tmp_path, monkeypatch, overfit_ckpt):
    ckpt, _ = overfit_ckpt
    _patch_overfit_make(monkeypatch)

    def all_fallback_apply(self, mesh, op):
        self.counts["apply_fallback:forced"] += 1
        return None

    monkeypatch.setattr(scalar_arm.Arm, "apply", all_fallback_apply)
    out = tmp_path / "run_zero_ops"

    rc = identity_9v.main([
        "--ckpt", str(ckpt), "--out", str(out), "--set", "seven", "--limit", "1",
        "--b", "2", "--k", "2", "--threads", "2", "--smoke",
    ])
    assert rc == 6
    summary = json.loads((out / "summary.json").read_text())
    assert summary["verdict"] == "SMOKE_FAIL"
    assert summary["counts"]["equal"] == 2
    assert summary["counts"]["scalar_ops"] == 0
    assert summary["counts"]["scalar_fallbacks"] > 0
    assert summary["counts"]["scalar_fallback_counts"]["apply_fallback:forced"] > 0
    assert summary["counts"]["vacuous"] is True
    assert summary["first_failure"] == {"reason": "zero_scalar_ops"}


@pytest.mark.parametrize(("val_iou", "m1v2_built", "expected_reason"), [
    (0.49, 45, "val_a_fast_iou"),
    (0.60, 39, "m1v2_built"),
])
def test_not_usable_exits_5_without_running_decodes(
    tmp_path, monkeypatch, real_nano5_ckpt, val_iou, m1v2_built, expected_reason
):
    ckpt, ckpt_sha = real_nano5_ckpt
    monkeypatch.setattr(identity_9v, "require_clean", lambda: None)
    monkeypatch.setattr(decode_v1, "beam", lambda *a, **kw: pytest.fail("beam must not run when NOT_USABLE"))

    eval_val = _write_eval_jsonl(tmp_path / "val.jsonl", ckpt_sha, [{"name": "v0", "set": "val_a512", "iou": val_iou}])
    eval_m1v2 = _write_eval_jsonl(tmp_path / "m1v2.jsonl", ckpt_sha, _m1v2_rows(m1v2_built))
    out = tmp_path / "not_usable"

    rc = identity_9v.main([
        "--ckpt", str(ckpt), "--out", str(out), "--threads", "2",
        "--eval-rows", str(eval_val), "--eval-m1v2", str(eval_m1v2),
    ])
    assert rc == 5
    summary = json.loads((out / "summary.json").read_text())
    assert summary["verdict"] == "NOT_USABLE"
    assert summary["usable"]["ok"] is False
    assert any(expected_reason in r for r in summary["usable"]["reasons"])
    assert summary["counts"]["rows"] == 0
    assert (out / "rows.jsonl").read_text() == ""


def test_smoke_with_not_usable_eval_rows_still_runs_and_prefixes_smoke(
    tmp_path, monkeypatch, overfit_ckpt
):
    ckpt, ckpt_sha = overfit_ckpt
    _patch_overfit_make(monkeypatch)
    eval_val = _write_eval_jsonl(tmp_path / "val.jsonl", ckpt_sha, [{"name": "v0", "set": "val_a512", "iou": 0.1}])
    out = tmp_path / "smoke_low_iou"

    rc = identity_9v.main([
        "--ckpt", str(ckpt), "--out", str(out), "--set", "seven", "--limit", "1",
        "--b", "2", "--k", "2", "--threads", "2", "--eval-rows", str(eval_val), "--smoke",
    ])
    assert rc == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["verdict"] == "SMOKE_PASS"
    assert summary["usable"]["ok"] is False


def test_smoke_with_real_value_weight_passes(tmp_path, monkeypatch, overfit_ckpt):
    ckpt, _ = overfit_ckpt
    _patch_overfit_make(monkeypatch)
    val_ckpt = tmp_path / "overfit_value.pt"
    torch.save({**torch.load(ckpt, map_location="cpu", weights_only=False), "stage": "value"}, val_ckpt)
    out = tmp_path / "smoke_vw"

    rc = identity_9v.main([
        "--ckpt", str(val_ckpt), "--out", str(out), "--set", "seven", "--limit", "1",
        "--b", "2", "--k", "2", "--value-weight", "1.0", "--threads", "2", "--smoke",
    ])
    assert rc == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["verdict"] == "SMOKE_PASS"
    assert summary["value_weight"] == 1.0
    assert summary["counts"]["diff"] == 0
    assert summary["counts"]["scalar_ops"] > 0
    assert summary["counts"]["scalar_fallbacks"] == 0


def test_eval_rows_ckpt_sha_mismatch_refused(tmp_path, monkeypatch, real_nano5_ckpt):
    ckpt, ckpt_sha = real_nano5_ckpt
    monkeypatch.setattr(identity_9v, "require_clean", lambda: None)

    bad_val = _write_eval_jsonl(tmp_path / "bad_val.jsonl", "0" * 64, [{"name": "v0", "set": "val_a512", "iou": 0.8}])
    good_m1v2 = _write_eval_jsonl(tmp_path / "good_m1v2.jsonl", ckpt_sha, _m1v2_rows(45))
    out1 = tmp_path / "out1"
    with pytest.raises(SystemExit, match="ckpt_sha256"):
        identity_9v.main([
            "--ckpt", str(ckpt), "--out", str(out1),
            "--eval-rows", str(bad_val), "--eval-m1v2", str(good_m1v2),
        ])
    assert not out1.exists()

    good_val = _write_eval_jsonl(tmp_path / "good_val.jsonl", ckpt_sha, [{"name": "v0", "set": "val_a512", "iou": 0.8}])
    bad_m1v2 = _write_eval_jsonl(tmp_path / "bad_m1v2.jsonl", "f" * 64, _m1v2_rows(45))
    out2 = tmp_path / "out2"
    with pytest.raises(SystemExit, match="ckpt_sha256"):
        identity_9v.main([
            "--ckpt", str(ckpt), "--out", str(out2),
            "--eval-rows", str(good_val), "--eval-m1v2", str(bad_m1v2),
        ])
    assert not out2.exists()

    no_sha = tmp_path / "no_sha.jsonl"
    no_sha.write_text(json.dumps({"name": "v0", "set": "val_a512", "iou": 0.8}) + "\n")
    out3 = tmp_path / "out3"
    with pytest.raises(SystemExit, match="ckpt_sha256"):
        identity_9v.main(["--ckpt", str(ckpt), "--out", str(out3), "--eval-rows", str(no_sha), "--smoke"])
    assert not out3.exists()


def test_refuses_dirty_tree_existing_out_and_held_out_paths(tmp_path, monkeypatch, real_nano5_ckpt):
    ckpt, ckpt_sha = real_nano5_ckpt

    # Existing OUTDIR refused
    existing = tmp_path / "existing"
    existing.mkdir()
    monkeypatch.setattr(identity_9v, "require_clean", lambda: None)
    eval_val = _write_eval_jsonl(tmp_path / "val.jsonl", ckpt_sha, [{"name": "v0", "set": "val_a512", "iou": 0.8}])
    with pytest.raises(SystemExit, match="exists"):
        identity_9v.main(["--ckpt", str(ckpt), "--out", str(existing), "--eval-rows", str(eval_val)])

    # Non-smoke requires --eval-rows
    with pytest.raises(SystemExit, match="eval-rows"):
        identity_9v.main(["--ckpt", str(ckpt), "--out", str(tmp_path / "missing_eval")])

    # Dirty tree refused without --smoke
    def _dirty():
        raise SystemExit("refusing: dirty tree")

    monkeypatch.setattr(identity_9v, "require_clean", _dirty)
    with pytest.raises(SystemExit, match="dirty"):
        identity_9v.main(["--ckpt", str(ckpt), "--out", str(tmp_path / "dirty_out"), "--eval-rows", str(eval_val)])

    # Held-out paths refused
    for bad in ("targets/h1", "targets/h2", "targets/h1/sub.jsonl"):
        with pytest.raises(SystemExit, match="refusing held-out"):
            identity_9v.main(["--ckpt", str(ckpt), "--out", str(tmp_path / "h_out"), "--eval-rows", bad, "--smoke"])


@pytest.mark.parametrize("partial", [["--set", "seven"], ["--limit", "3"]])
def test_partial_set_never_gives_a_counting_verdict(tmp_path, monkeypatch, real_nano5_ckpt, partial):
    ckpt, ckpt_sha = real_nano5_ckpt
    monkeypatch.setattr(identity_9v, "require_clean", lambda: None)
    monkeypatch.setattr(decode_v1, "beam", lambda *a, **kw: pytest.fail("beam must not run"))
    eval_val = _write_eval_jsonl(tmp_path / "val.jsonl", ckpt_sha, [{"name": "v0", "set": "val_a512", "iou": 0.8}])
    with pytest.raises(SystemExit, match="verdict that counts"):
        identity_9v.main(["--ckpt", str(ckpt), "--out", str(tmp_path / "o"), "--eval-rows", str(eval_val), *partial])


def test_real_run_refuses_a_checkpoint_without_a_passed_end_check(tmp_path, monkeypatch, real_nano5_ckpt):
    monkeypatch.setattr(identity_9v, "require_clean", lambda: None)
    z = torch.load(real_nano5_ckpt[0], map_location="cpu", weights_only=False)
    ckpt = tmp_path / "best.pt"
    torch.save({**z, "usable": False}, ckpt)
    sha = identity_9v.inputs.sha256(ckpt)
    val = _write_eval_jsonl(tmp_path / "val.jsonl", sha, [{"name": "v0", "set": "val_a512", "iou": 0.8}])
    m1v2 = _write_eval_jsonl(tmp_path / "m1v2.jsonl", sha, _m1v2_rows(45))
    with pytest.raises(SystemExit, match="not marked usable"):
        identity_9v.main(["--ckpt", str(ckpt), "--out", str(tmp_path / "out"), "--eval-rows", str(val),
                          "--eval-m1v2", str(m1v2)])
