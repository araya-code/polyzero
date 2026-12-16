"""Tests for scripts/d55_value_weight.py (D55 beam value weight selection and confirmation)."""
import json
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from polyzero import ir
from polyzero.config import load_config
from polyzero.data.store import Store
from polyzero.model.brain_v1 import make
from polyzero.model.provenance import sha256
from scripts import d55_value_weight as D55

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config()


@pytest.fixture(scope="module")
def ckpt_with_value(tmp_path_factory):
    """Real nano5 checkpoint with initialized (value-present) weights."""
    torch.manual_seed(0)
    model = make("nano5", CFG)
    ckpt = tmp_path_factory.mktemp("ckpt_val") / "best.pt"
    torch.save({"model": model.state_dict(), "step": 10, "preset": "nano5", "stage": "value", "usable": True}, ckpt)
    return ckpt, sha256(ckpt)


@pytest.fixture(scope="module")
def ckpt_no_value(tmp_path_factory):
    """nano5 checkpoint stripped of leaf.* and value_q weights."""
    torch.manual_seed(0)
    model = make("nano5", CFG)
    sd = {k: v for k, v in model.state_dict().items() if not (k.startswith("leaf.") or k == "value_q")}
    ckpt = tmp_path_factory.mktemp("ckpt_noval") / "policy_only.pt"
    torch.save({"model": sd, "step": 10, "preset": "nano5"}, ckpt)
    return ckpt, sha256(ckpt)


def _write_identity(path, ckpt_sha, verdict="PASS", value_weight=0.0):
    doc = {
        "verdict": verdict,
        "value_weight": value_weight,
        "provenance": {"ckpt_sha256": ckpt_sha},
    }
    path.write_text(json.dumps(doc))
    return path


def _fake_progs(n):
    """Deterministic dummy (rid, prog) list using real kinds/budgets from kinds_v1."""
    prog = ir.load(ROOT / "examples" / "barrel.yaml")
    kinds = [("treasure_chest", "tiny"), ("wooden_cart", "small"), ("throne", "medium"), ("shield", "tiny")]
    out = []
    for i in range(n):
        kind, budget = kinds[i % len(kinds)]
        out.append((f"{kind}/{budget}/p0/{i}", prog))
    return out


def _make_stub(table, *, sleep_by_key=None, on_call=None):
    """Build a beam_score stub backed by a dict {(name, w): (iou, seconds, leaves, error, gate)}."""
    calls = []

    def stub(model, name, prog, cfg, B=8, K=16, native="scalar", value_weight=0.0):
        w = int(value_weight)
        calls.append((name, w))
        if on_call is not None:
            on_call(name, w, calls)
        if sleep_by_key is not None and (name, w) in sleep_by_key:
            time.sleep(sleep_by_key[(name, w)])
        entry = table.get((name, w), (0.5, 0.05, 4 if w > 0 else 0, None, []))
        iou, sec, leaves, err, gate = entry
        stats = {"steps": 3, "expansions": 3, "children_tried": 6, "deduped": 0, "max_live": 2}
        if w > 0:
            stats.update(leaves_valued=leaves, value_calls=3)
        return {
            "name": name,
            "iou": round(float(iou), 5),
            "raw_iou": None if err else float(iou),
            "gate": list(gate),
            "error": err,
            "tokens": 12,
            "parts": None if err else 2,
            "seconds": float(sec),
            "decoder": "beam",
            "b": B,
            "k": K,
            "native": native,
            "value_weight": float(w),
            "dead": {},
            "stats": stats,
            "n_finished": 0 if err else 1,
            "best_rank": None if err else 0,
            "iou_rank0": None if err else round(float(iou), 5),
        }

    return stub, calls


def _patch_clean_and_progs(monkeypatch, n_progs=384):
    progs = _fake_progs(n_progs)
    monkeypatch.setattr(D55, "require_clean", lambda: None)
    monkeypatch.setattr(D55, "val_a512", lambda store, cfg, n=512: progs[:n])
    return progs


def test_selection_and_tie():
    names = ["p0", "p1"]
    # Case A: w=0 is highest, w=3 is highest among w > 0 -> selects 3.
    rows_a = {}
    for w, val in [(0, 0.95), (1, 0.5), (3, 0.8), (10, 0.6)]:
        for n in names:
            rows_a[(1, w, n)] = {"iou": val}
    w_star, means = D55.select_block1(rows_a, names)
    assert w_star == 3
    assert means[0] == pytest.approx(0.95)

    # Case B: tie between w=1 and w=3 (and w=10) -> smaller w (1) wins.
    rows_b = {}
    for w, val in [(0, 0.2), (1, 0.7), (3, 0.7), (10, 0.7)]:
        for n in names:
            rows_b[(1, w, n)] = {"iou": val}
    w_star, _ = D55.select_block1(rows_b, names)
    assert w_star == 1

    # Case C: tie between w=3 and w=10 -> smaller w (3) wins.
    rows_c = {}
    for w, val in [(0, 0.2), (1, 0.4), (3, 0.75), (10, 0.75)]:
        for n in names:
            rows_c[(1, w, n)] = {"iou": val}
    w_star, _ = D55.select_block1(rows_c, names)
    assert w_star == 3


def test_confirm_uses_block2_only_planted_loser(tmp_path, monkeypatch, capsys, ckpt_with_value):
    ckpt, ckpt_sha = ckpt_with_value
    progs = _patch_clean_and_progs(monkeypatch, 384)
    ident = _write_identity(tmp_path / "id.json", ckpt_sha)
    store = tmp_path / "store"
    store.mkdir()

    # Planted: w=3 wins block 1 (0..191) strongly, loses to w=0 on block 2 (192..383).
    table = {}
    for i, (name, _) in enumerate(progs):
        if i < 192:
            table[(name, 0)] = (0.4, 0.1, 0, None, [])
            table[(name, 1)] = (0.5, 0.1, 4, None, [])
            table[(name, 3)] = (0.9, 0.1, 6, None, [])
            table[(name, 10)] = (0.45, 0.1, 8, None, [])
        else:
            table[(name, 0)] = (0.8, 0.1, 0, None, [])
            table[(name, 1)] = (0.99, 0.1, 4, None, [])
            table[(name, 3)] = (0.0 if i % 4 == 0 else 0.3, 0.1, 6, "ir:test" if i % 4 == 0 else None, [])
            table[(name, 10)] = (0.99, 0.1, 8, None, [])

    stub, calls = _make_stub(table)
    monkeypatch.setattr(D55, "beam_score", stub)

    out = tmp_path / "out"
    rc = D55.main(["--ckpt", str(ckpt), "--store", str(store), "--out", str(out),
                   "--workers", "1", "--threads", "4", "--identity", str(ident)])
    assert rc == 0

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["verdict"] == "W=0"
    assert "zero_reasons" not in lines[0]

    select = json.loads((out / "select.json").read_text())
    assert select["selected_w"] == 3

    summary = json.loads((out / "summary.json").read_text())
    assert summary["verdict"] == "W=0"
    assert summary["frozen_w"] == 0
    assert summary["part1"]["selected_w"] == 3
    assert summary["part2"]["w_star"] == 3
    assert summary["part2"]["passed"] is False
    assert summary["part2"]["ci_low"] < 0.0
    assert set(summary["part2"]["arms"].keys()) == {"0", "3"}
    # Block 2 only ran w=0 and w*=3 (never w=1 or w=10).
    b2_names = {name for name, _ in progs[192:384]}
    b2_calls = [(n, w) for n, w in calls if n in b2_names]
    assert {w for _, w in b2_calls} == {0, 3}
    assert len(b2_calls) == 192 * 2
    # Pooled means / zero_reasons are absent at top level; cost figures remain.
    for pooled_key in ("per_family", "per_budget", "zero_reasons"):
        assert pooled_key not in summary
    assert summary["seconds_per_program"] > 0.0
    assert summary["leaves_valued"] > 0
    assert summary["leaves_per_sec"] > 0.0
    # Per-arm family, budget, and zero_reasons match the stub table for part 1 and part 2.
    p1_w3 = summary["part1"]["arms"]["3"]
    assert p1_w3["zero_reasons"] == {}
    assert p1_w3["by_family"] == {"medieval_fantasy": {"n": 192, "mean_iou": pytest.approx(0.9), "zero": 0}}
    assert p1_w3["by_budget"] == {
        "medium": {"n": 48, "mean_iou": pytest.approx(0.9), "zero": 0},
        "small": {"n": 48, "mean_iou": pytest.approx(0.9), "zero": 0},
        "tiny": {"n": 96, "mean_iou": pytest.approx(0.9), "zero": 0},
    }
    p2_w3 = summary["part2"]["arms"]["3"]
    assert p2_w3["zero_reasons"] == {"ir:test": 48}
    assert p2_w3["by_family"] == {"medieval_fantasy": {"n": 192, "mean_iou": pytest.approx(0.225), "zero": 48}}
    assert p2_w3["by_budget"] == {
        "medium": {"n": 48, "mean_iou": pytest.approx(0.3), "zero": 0},
        "small": {"n": 48, "mean_iou": pytest.approx(0.3), "zero": 0},
        "tiny": {"n": 96, "mean_iou": pytest.approx(0.15), "zero": 48},
    }
    assert set(summary["seven"].keys()) == {"0", "3"}
    assert summary["seven"]["0"]["n"] == 7
    assert summary["provenance"]["ckpt_sha256"] == ckpt_sha
    assert "git" in summary["provenance"]
    assert "config_sha256" in summary["provenance"]
    assert "d55_script_sha256" in summary["provenance"]
    assert "eval_step7_script_sha256" in summary["provenance"]


def test_confirm_passes_and_bootstrap_exact(tmp_path, monkeypatch, ckpt_with_value):
    ckpt, ckpt_sha = ckpt_with_value
    progs = _patch_clean_and_progs(monkeypatch, 384)
    ident = _write_identity(tmp_path / "id.json", ckpt_sha)
    store = tmp_path / "store"
    store.mkdir()

    table = {}
    b2_diffs = []
    for i, (name, _) in enumerate(progs):
        if i < 192:
            table[(name, 0)] = (0.5, 0.05, 0, None, [])
            table[(name, 1)] = (0.6, 0.05, 2, None, [])
            table[(name, 3)] = (0.7, 0.05, 3, None, [])
            table[(name, 10)] = (0.85, 0.05, 5, None, [])
        else:
            base = 0.4 + 0.001 * (i - 192)
            gain = 0.08 if (i % 3 != 0) else -0.01
            table[(name, 0)] = (round(base, 5), 0.05, 0, None, [])
            table[(name, 10)] = (round(base + gain, 5), 0.05, 5, None, [])
            b2_diffs.append(round(base + gain, 5) - round(base, 5))

    rng = np.random.default_rng(0)
    diffs_arr = np.asarray(b2_diffs, dtype=np.float64)
    boot = diffs_arr[rng.integers(0, len(diffs_arr), size=(10000, len(diffs_arr)))].mean(axis=1)
    exp_lo, exp_hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))

    stub, _ = _make_stub(table)
    monkeypatch.setattr(D55, "beam_score", stub)
    out = tmp_path / "out"
    rc = D55.main(["--ckpt", str(ckpt), "--store", str(store), "--out", str(out),
                   "--workers", "1", "--threads", "4", "--identity", str(ident)])
    assert rc == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["verdict"] == "W=10"
    assert summary["frozen_w"] == 10
    assert summary["part2"]["ci_low"] == exp_lo
    assert summary["part2"]["ci_high"] == exp_hi
    assert summary["part2"]["passed"] is True


def test_bootstrap_exact_zero_boundary(tmp_path, monkeypatch, ckpt_with_value):
    """At exact lower bound == 0.0, > fails and verdict must be W=0 (never >=)."""
    ckpt, ckpt_sha = ckpt_with_value
    progs = _patch_clean_and_progs(monkeypatch, 384)
    ident = _write_identity(tmp_path / "id.json", ckpt_sha)
    store = tmp_path / "store"
    store.mkdir()

    table = {}
    for i, (name, _) in enumerate(progs):
        if i < 192:
            table[(name, 0)] = (0.3, 0.01, 0, None, [])
            table[(name, 1)] = (0.9, 0.01, 2, None, [])
            table[(name, 3)] = (0.4, 0.01, 2, None, [])
            table[(name, 10)] = (0.5, 0.01, 2, None, [])
        else:
            # Identical IoU on every program in block 2 -> every resample mean is 0.0 -> ci_low == 0.0.
            table[(name, 0)] = (0.6, 0.01, 0, None, [])
            table[(name, 1)] = (0.6, 0.01, 2, None, [])

    stub, _ = _make_stub(table)
    monkeypatch.setattr(D55, "beam_score", stub)
    out = tmp_path / "out_zero"
    rc = D55.main(["--ckpt", str(ckpt), "--store", str(store), "--out", str(out),
                   "--workers", "1", "--threads", "4", "--identity", str(ident)])
    assert rc == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["part2"]["ci_low"] == 0.0
    assert summary["part2"]["passed"] is False
    assert summary["verdict"] == "W=0"


def test_cost_guard_seconds_only_and_halving(tmp_path, monkeypatch, ckpt_with_value):
    ckpt, ckpt_sha = ckpt_with_value
    progs = _patch_clean_and_progs(monkeypatch, 384)
    ident = _write_identity(tmp_path / "id.json", ckpt_sha)
    store = tmp_path / "store"
    store.mkdir()

    def run_with_ious(tag, iou_shift):
        table = {}
        for i, (name, _) in enumerate(progs):
            for w in (0, 1, 3, 10):
                # 200 s per eval at 4 workers -> 1152 * 200 / 4 = 57,600 s = 16.0 h > 12 h -> halve to 96.
                iou = min(1.0, max(0.0, 0.2 + 0.05 * w + iou_shift))
                table[(name, w)] = (iou, 200.0 if i < 16 else 0.01, 2 if w > 0 else 0, None, [])
        out = tmp_path / tag
        guard_seen_before_16 = []

        def on_call(name, w, calls):
            if name == progs[16][0]:
                guard_seen_before_16.append((out / "guard.json").exists())

        stub, _ = _make_stub(table, on_call=on_call)
        monkeypatch.setattr(D55, "beam_score", stub)
        rc = D55.main(["--ckpt", str(ckpt), "--store", str(store), "--out", str(out),
                       "--workers", "1", "--threads", "4", "--identity", str(ident)])
        assert rc == 0
        assert guard_seen_before_16 and all(guard_seen_before_16)
        return json.loads((out / "guard.json").read_text()), json.loads((out / "summary.json").read_text())

    g1, s1 = run_with_ious("run_a", 0.0)
    g2, s2 = run_with_ious("run_b", 0.35)
    assert g1 == g2
    assert g1["halved"] is True
    assert g1["used_block_size"] == 96
    assert s1["part1"]["n"] == 96
    assert s1["part2"]["n"] == 96
    assert s2["part1"]["n"] == 96

    # Check non-halving path when pilot seconds are small.
    table_fast = {(name, w): (0.5 + 0.01 * w, 0.5, 2 if w > 0 else 0, None, [])
                  for name, _ in progs for w in (0, 1, 3, 10)}
    stub_fast, _ = _make_stub(table_fast)
    monkeypatch.setattr(D55, "beam_score", stub_fast)
    out_fast = tmp_path / "run_fast"
    assert D55.main(["--ckpt", str(ckpt), "--store", str(store), "--out", str(out_fast),
                     "--workers", "1", "--threads", "4", "--identity", str(ident)]) == 0
    g_fast = json.loads((out_fast / "guard.json").read_text())
    assert g_fast["halved"] is False
    assert g_fast["used_block_size"] == 192


def test_resume_continues_without_second_scoring(tmp_path, monkeypatch, ckpt_with_value):
    ckpt, ckpt_sha = ckpt_with_value
    progs = _patch_clean_and_progs(monkeypatch, 12)
    store = tmp_path / "store"
    store.mkdir()

    table = {(name, w): (0.3 + 0.05 * w, 0.02, 2 if w > 0 else 0, None, [])
             for name, _ in progs for w in (0, 1, 3, 10)}

    # Uninterrupted baseline.
    stub_ref, _ = _make_stub(table)
    monkeypatch.setattr(D55, "beam_score", stub_ref)
    out_ref = tmp_path / "ref"
    assert D55.main(["--ckpt", str(ckpt), "--store", str(store), "--out", str(out_ref),
                     "--workers", "1", "--threads", "4", "--smoke", "6"]) == 0
    ref_summary = json.loads((out_ref / "summary.json").read_text())

    # Interrupted run: fail on the 3rd program of block 2.
    fail_target = progs[8][0]

    def fail_on_b2(name, w, calls):
        if name == fail_target and w == 10:
            raise RuntimeError("simulated interruption")

    stub_1, calls_1 = _make_stub(table, on_call=fail_on_b2)
    monkeypatch.setattr(D55, "beam_score", stub_1)
    out_res = tmp_path / "resumed"
    with pytest.raises(RuntimeError, match="simulated interruption"):
        D55.main(["--ckpt", str(ckpt), "--store", str(store), "--out", str(out_res),
                  "--workers", "1", "--threads", "4", "--smoke", "6"])
    assert not (out_res / "summary.json").exists()
    partial_rows = [json.loads(l) for l in (out_res / "rows.jsonl").read_text().splitlines() if l.strip()]
    already_keys = {(r["block"], int(r["w"]), r["name"]) for r in partial_rows}
    assert len(partial_rows) == 6 * 4 + 5  # all 24 block-1 rows + 5 block-2 rows before interruption

    # Restart with same inputs: must NOT re-score any existing key.
    stub_2, calls_2 = _make_stub(table)
    monkeypatch.setattr(D55, "beam_score", stub_2)
    assert D55.main(["--ckpt", str(ckpt), "--store", str(store), "--out", str(out_res),
                     "--workers", "1", "--threads", "4", "--smoke", "6"]) == 0

    b1_names = {n for n, _ in progs[:6]}
    for name, w in calls_2:
        if name in b1_names:
            raise AssertionError(f"re-scored block 1 key {(name, w)}")
        if (2, w, name) in already_keys:
            raise AssertionError(f"re-scored block 2 key {(2, w, name)}")

    res_summary = json.loads((out_res / "summary.json").read_text())
    assert res_summary == ref_summary

    # Restart with changed setting, ckpt sha, or git commit must refuse.
    with pytest.raises(SystemExit):
        D55.main(["--ckpt", str(ckpt), "--store", str(store), "--out", str(out_res),
                  "--workers", "1", "--threads", "2", "--smoke", "6"])
    other_ckpt = tmp_path / "other.pt"
    torch.save({"model": make("nano5", CFG).state_dict(), "step": 11, "preset": "nano5", "usable": True}, other_ckpt)
    with pytest.raises(SystemExit):
        D55.main(["--ckpt", str(other_ckpt), "--store", str(store), "--out", str(out_res),
                  "--workers", "1", "--threads", "4", "--smoke", "6"])
    orig_prov = D55.provenance
    monkeypatch.setattr(D55, "provenance", lambda **kw: {**orig_prov(**kw), "git": "deadbeef" * 5})
    with pytest.raises(SystemExit):
        D55.main(["--ckpt", str(ckpt), "--store", str(store), "--out", str(out_res),
                  "--workers", "1", "--threads", "4", "--smoke", "6"])


def test_missing_or_double_row_errors_no_verdict(tmp_path, monkeypatch, ckpt_with_value):
    ckpt, ckpt_sha = ckpt_with_value
    progs = _patch_clean_and_progs(monkeypatch, 8)
    store = tmp_path / "store"
    store.mkdir()
    table = {(name, w): (0.4 + 0.05 * w, 0.02, 1, None, []) for name, _ in progs for w in (0, 1, 3, 10)}
    stub, _ = _make_stub(table)
    monkeypatch.setattr(D55, "beam_score", stub)

    # Double row in rows.jsonl -> error, no summary.json.
    out_dup = tmp_path / "dup"
    out_dup.mkdir()
    dup_row = {"block": 1, "w": 0, "name": progs[0][0], "iou": 0.4, "seconds": 0.02, "ckpt_sha256": ckpt_sha}
    (out_dup / "rows.jsonl").write_text(json.dumps(dup_row) + "\n" + json.dumps(dup_row) + "\n")
    with pytest.raises(SystemExit, match="duplicate row"):
        D55.main(["--ckpt", str(ckpt), "--store", str(store), "--out", str(out_dup),
                  "--workers", "1", "--threads", "4", "--smoke", "4"])
    assert not (out_dup / "summary.json").exists()

    # Missing row during confirm -> error, no summary.json.
    out_miss = tmp_path / "miss"
    orig_confirm = D55.confirm_block2
    monkeypatch.setattr(D55, "confirm_block2",
                        lambda rows_by_key, b2_names, w_star: orig_confirm({}, b2_names, w_star))
    with pytest.raises(SystemExit, match="missing block 2 row"):
        D55.main(["--ckpt", str(ckpt), "--store", str(store), "--out", str(out_miss),
                  "--workers", "1", "--threads", "4", "--smoke", "4"])
    assert not (out_miss / "summary.json").exists()


def test_refusals(tmp_path, monkeypatch, ckpt_with_value, ckpt_no_value):
    ckpt, ckpt_sha = ckpt_with_value
    noval_ckpt, _ = ckpt_no_value
    ident = _write_identity(tmp_path / "id.json", ckpt_sha)
    store = tmp_path / "store"
    Store(store, create=True)
    _patch_clean_and_progs(monkeypatch, 384)

    base = ["--ckpt", str(ckpt), "--store", str(store), "--workers", "1", "--threads", "4"]

    # Dirty tree without --smoke refuses.
    monkeypatch.setattr(D55, "require_clean", lambda: (_ for _ in ()).throw(SystemExit("dirty")))
    with pytest.raises(SystemExit, match="dirty"):
        D55.main([*base, "--out", str(tmp_path / "r1"), "--identity", str(ident)])

    # Restore clean mock for remaining checks.
    monkeypatch.setattr(D55, "require_clean", lambda: None)

    # GPU visible refuses.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(SystemExit, match="GPU"):
        D55.main([*base, "--out", str(tmp_path / "r_gpu"), "--identity", str(ident)])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # Held-out paths refuse.
    with pytest.raises(SystemExit, match="held-out"):
        D55.main(["--ckpt", str(ckpt), "--store", "targets/h1", "--out", str(tmp_path / "r_h1"),
                  "--identity", str(ident)])
    with pytest.raises(SystemExit, match="held-out"):
        D55.main(["--ckpt", str(ckpt), "--store", str(store), "--out", "targets/h2/out",
                  "--identity", str(ident)])

    # Checkpoint without value weights refuses.
    with pytest.raises(SystemExit, match="value weights"):
        D55.main(["--ckpt", str(noval_ckpt), "--store", str(store), "--out", str(tmp_path / "r_noval"),
                  "--identity", str(ident)])

    # Missing --identity without --smoke refuses.
    with pytest.raises(SystemExit, match="--identity"):
        D55.main([*base, "--out", str(tmp_path / "r_noid")])

    # Nonexistent --identity file refuses.
    with pytest.raises(SystemExit, match="does not exist"):
        D55.main([*base, "--out", str(tmp_path / "r_noid2"), "--identity", str(tmp_path / "nope.json")])

    # Identity verdict != PASS refuses (FAIL and SMOKE_PASS).
    for bad_v in ("FAIL", "SMOKE_PASS", "NOT_USABLE"):
        bad_id = _write_identity(tmp_path / f"id_{bad_v}.json", ckpt_sha, verdict=bad_v)
        with pytest.raises(SystemExit, match="verdict"):
            D55.main([*base, "--out", str(tmp_path / f"r_{bad_v}"), "--identity", str(bad_id)])

    # Identity ckpt_sha256 differs refuses.
    bad_sha = _write_identity(tmp_path / "id_sha.json", "0" * 64)
    with pytest.raises(SystemExit, match="ckpt_sha256"):
        D55.main([*base, "--out", str(tmp_path / "r_sha"), "--identity", str(bad_sha)])

    # Identity value_weight != 0 refuses.
    bad_vw = _write_identity(tmp_path / "id_vw.json", ckpt_sha, value_weight=1.0)
    with pytest.raises(SystemExit, match="value_weight"):
        D55.main([*base, "--out", str(tmp_path / "r_vw"), "--identity", str(bad_vw)])

    # Store with fewer than 384 val-A programs refuses without --smoke.
    monkeypatch.setattr(D55, "val_a512", lambda s, cfg, n=512: _fake_progs(383))
    with pytest.raises(SystemExit, match="384"):
        D55.main([*base, "--out", str(tmp_path / "r_small"), "--identity", str(ident)])

    # Store with fewer than 2*N val-A programs refuses with --smoke N.
    monkeypatch.setattr(D55, "val_a512", lambda s, cfg, n=512: _fake_progs(3))
    with pytest.raises(SystemExit, match="4"):
        D55.main([*base, "--out", str(tmp_path / "r_smoke_small"), "--smoke", "2"])


def test_one_worker_equals_three_workers_and_smoke_prefix(tmp_path, monkeypatch, ckpt_with_value):
    ckpt, _ = ckpt_with_value
    progs = _patch_clean_and_progs(monkeypatch, 8)
    store = tmp_path / "store"
    store.mkdir()

    table = {}
    sleeps = {}
    for i, (name, _) in enumerate(progs):
        for w in (0, 1, 3, 10):
            iou = 0.3 + 0.05 * i + (0.25 if w == 3 else 0.01 * w)
            table[(name, w)] = (min(1.0, iou), 0.05 + 0.01 * ((i + w) % 3), 3 if w > 0 else 0, None, [])
            # Vary completion delays so 3 workers finish out of submission order.
            sleeps[(name, w)] = 0.015 * ((3 - i) % 3)

    stub, _ = _make_stub(table, sleep_by_key=sleeps)
    monkeypatch.setattr(D55, "beam_score", stub)

    out1 = tmp_path / "w1"
    out3 = tmp_path / "w3"
    assert D55.main(["--ckpt", str(ckpt), "--store", str(store), "--out", str(out1),
                     "--workers", "1", "--threads", "2", "--smoke", "4"]) == 0
    assert D55.main(["--ckpt", str(ckpt), "--store", str(store), "--out", str(out3),
                     "--workers", "3", "--threads", "2", "--smoke", "4"]) == 0

    rows1 = {
        (r["block"], r["w"], r["name"]): r
        for r in (json.loads(l) for l in (out1 / "rows.jsonl").read_text().splitlines() if l.strip())
    }
    rows3 = {
        (r["block"], r["w"], r["name"]): r
        for r in (json.loads(l) for l in (out3 / "rows.jsonl").read_text().splitlines() if l.strip())
    }
    assert rows1 == rows3

    s1 = json.loads((out1 / "summary.json").read_text())
    s3 = json.loads((out3 / "summary.json").read_text())
    assert s1["verdict"] == "SMOKE_W=3"
    assert s1["verdict"] == s3["verdict"]
    s1_cmp = {k: v for k, v in s1.items() if k not in ("settings", "guard")}
    s3_cmp = {k: v for k, v in s3.items() if k not in ("settings", "guard")}
    assert s1_cmp == s3_cmp
    assert json.loads((out1 / "select.json").read_text()) == json.loads((out3 / "select.json").read_text())

    # Order independence: reverse rows.jsonl line order, recompute via restart -> identical outputs.
    lines = (out3 / "rows.jsonl").read_text().splitlines()
    (out3 / "rows.jsonl").write_text("\n".join(reversed(lines)) + "\n")
    for fn in ("guard.json", "select.json", "summary.json"):
        (out3 / fn).unlink()
    assert D55.main(["--ckpt", str(ckpt), "--store", str(store), "--out", str(out3),
                     "--workers", "3", "--threads", "2", "--smoke", "4"]) == 0
    assert json.loads((out3 / "summary.json").read_text()) == s3


def test_real_run_refuses_a_checkpoint_without_a_passed_end_check(tmp_path, monkeypatch, ckpt_with_value):
    _patch_clean_and_progs(monkeypatch, 384)
    ckpt = tmp_path / "best.pt"
    torch.save({**torch.load(ckpt_with_value[0], map_location="cpu", weights_only=False), "usable": False}, ckpt)
    store = tmp_path / "store"
    Store(store, create=True)
    ident = _write_identity(tmp_path / "id.json", sha256(ckpt))
    with pytest.raises(SystemExit, match="not marked usable"):
        D55.main(["--ckpt", str(ckpt), "--store", str(store), "--workers", "1", "--threads", "4",
                  "--out", str(tmp_path / "out"), "--identity", str(ident)])
