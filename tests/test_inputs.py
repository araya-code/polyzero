"""Tests for polyzero/model/inputs.py and step-7 input/stage/precision guards (items 2, 3, 7)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.data.store import Store  # noqa: E402
from polyzero.gen import generate  # noqa: E402
from polyzero.kernel import width_nf  # noqa: E402
from polyzero.model import inputs  # noqa: E402
from polyzero.model.brain_v1 import make  # noqa: E402
from polyzero.model.precompute import pack  # noqa: E402
from polyzero.model.samples import program_samples  # noqa: E402
from scripts import d55_value_weight as D55  # noqa: E402
from scripts import eval_step7 as E  # noqa: E402
from scripts import identity_9v as I9  # noqa: E402
from scripts import precompute_step7 as P  # noqa: E402

CFG = load_config()


def _make_manifest_and_store(tmp_path, splits=("train", "val_a")):
    rows = []
    specs = [
        ("rocket", "tiny", "plain", 0, "train"),
        ("pine_tree", "tiny", "plain", 36, "val_a"),
        ("fence_section", "tiny", "plain", 38, "test"),
    ]
    for kind, budget, preset, seed, split in specs:
        nf, _, _ = width_nf.normalise(generate(kind, budget, preset, seed, CFG), CFG, check=False)
        rows.append({
            "kind": kind, "budget": budget, "preset": preset, "seed": seed,
            "split": split, "hash": ir.canonical_hash(nf, CFG), "nf_repairs": 0,
        })
    prog_path = tmp_path / "programs.jsonl"
    prog_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    per_kind = {r["kind"]: {r["split"]: 1} for r in rows}
    man_path = tmp_path / "manifest.json"
    man_path.write_text(json.dumps({
        "programs": len(rows),
        "programs_sha256": inputs.sha256(prog_path),
        "per_kind": per_kind,
    }))

    store_dir = tmp_path / "store"
    store = Store(store_dir, create=True)
    w = store.writer("p0")
    for r in rows:
        if r["split"] not in splits:
            continue
        nf, _, _ = width_nf.normalise(generate(r["kind"], r["budget"], r["preset"], r["seed"], CFG), CFG, check=False)
        samples, tokens = program_samples(nf, CFG)
        rec, arrays = pack(samples, tokens)
        rid = f"{r['kind']}/{r['budget']}/{r['preset']}/{r['seed']}"
        w.add({"type": "program", "id": rid, "split": r["split"], "hash": r["hash"],
               "cell": [r["kind"], r["budget"], r["preset"]], "step7": rec}, arrays)
    w.commit()
    store.merge()
    (store_dir / "precompute_meta.json").write_text(json.dumps({
        "programs": str(prog_path),
        "manifest": str(man_path),
        "programs_sha256": inputs.sha256(prog_path),
        "manifest_sha256": inputs.sha256(man_path),
        "splits": list(splits),
    }))
    return store_dir, man_path, prog_path, rows


def test_refuse_held_out_resolves_symlinks(tmp_path):
    for bad in ("targets/h1", "targets/h2", "targets/h1/foo.yaml", "./targets/h2/bar"):
        with pytest.raises(ValueError, match="held-out"):
            inputs.refuse_held_out(bad)

    link_h1 = tmp_path / "alias_h1"
    link_h1.symlink_to(ROOT / "targets" / "h1")
    with pytest.raises(ValueError, match="held-out"):
        inputs.refuse_held_out(link_h1)
    with pytest.raises(ValueError, match="held-out"):
        inputs.refuse_held_out(link_h1 / "nested.yaml")

    link_targets = tmp_path / "alias_targets"
    link_targets.symlink_to(ROOT / "targets")
    with pytest.raises(ValueError, match="held-out"):
        inputs.refuse_held_out(link_targets / "h2" / "x.yaml")

    # Safe paths (including m1v2) are allowed.
    inputs.refuse_held_out(ROOT / "targets" / "m1v2", tmp_path / "ok.json", None)


@pytest.mark.parametrize("child", ["precompute_meta.json", "meta.json", "index.jsonl", "shards/p0-0.npz"])
def test_check_store_manifest_refuses_held_out_child_symlink(tmp_path, child):
    store, _, _, _ = _make_manifest_and_store(tmp_path)
    # Put valid fixture bytes behind a forbidden path in this temporary directory.
    forbidden = tmp_path / "targets" / "h1" / Path(child).name
    forbidden.parent.mkdir(parents=True)
    path = store / child
    path.rename(forbidden)
    path.symlink_to(forbidden)
    with pytest.raises(ValueError, match="held-out"):
        inputs.check_store_manifest(store)


def test_check_store_manifest_guards(tmp_path):
    store_dir, man_path, prog_path, rows = _make_manifest_and_store(tmp_path)
    inputs.check_store_manifest(store_dir)
    inputs.check_store_manifest(store_dir, splits=("val_a",))

    # Manifest sha mismatch
    bad_man = tmp_path / "bad_man.json"
    bad_man.write_text(man_path.read_text())
    man_doc = json.loads(bad_man.read_text())
    man_doc["programs"] = 999
    bad_man.write_text(json.dumps(man_doc))
    with pytest.raises(ValueError, match="manifest_sha256"):
        inputs.check_store_manifest(store_dir, manifest=bad_man)

    # Programs sha mismatch
    bad_prog = tmp_path / "bad_prog.jsonl"
    bad_prog.write_text(prog_path.read_text() + "\n")
    with pytest.raises(ValueError, match="programs_sha256"):
        inputs.check_store_manifest(store_dir, programs=bad_prog)

    # Wrong split membership in store
    tampered = tmp_path / "tampered_store"
    s2 = Store(tampered, create=True)
    w2 = s2.writer("p0")
    nf, _, _ = width_nf.normalise(generate("fence_section", "tiny", "plain", 38, CFG), CFG, check=False)
    samples, tokens = program_samples(nf, CFG)
    rec, arrays = pack(samples, tokens)
    w2.add({"type": "program", "id": "fence_section/tiny/plain/38", "split": "val_a",
            "hash": rows[2]["hash"], "cell": ["fence_section", "tiny", "plain"], "step7": rec}, arrays)
    w2.commit()
    s2.merge()
    (tampered / "precompute_meta.json").write_text((store_dir / "precompute_meta.json").read_text())
    with pytest.raises(ValueError, match="split mismatch"):
        inputs.check_store_manifest(tampered, splits=("val_a",))

    # Incomplete val_a split refused
    empty_val_store = tmp_path / "empty_val"
    s3 = Store(empty_val_store, create=True)
    w3 = s3.writer("p0")
    nf0, _, _ = width_nf.normalise(generate("rocket", "tiny", "plain", 0, CFG), CFG, check=False)
    sm0, tk0 = program_samples(nf0, CFG)
    r0, a0 = pack(sm0, tk0)
    w3.add({"type": "program", "id": "rocket/tiny/plain/0", "split": "train",
            "hash": rows[0]["hash"], "cell": ["rocket", "tiny", "plain"], "step7": r0}, a0)
    w3.commit()
    s3.merge()
    (empty_val_store / "precompute_meta.json").write_text((store_dir / "precompute_meta.json").read_text())
    with pytest.raises(ValueError, match="empty"):
        inputs.check_store_manifest(empty_val_store, splits=("val_a",))


@pytest.mark.parametrize("splits_arg", ["test", "held_out", "train,test", "val_a,held_out"])
def test_precompute_refuses_test_and_held_out(tmp_path, monkeypatch, splits_arg):
    _, man_path, prog_path, _ = _make_manifest_and_store(tmp_path)
    out = tmp_path / "pre_out"
    monkeypatch.setattr("sys.argv", [
        "precompute_step7.py", "--programs", str(prog_path), "--manifest", str(man_path),
        "--out", str(out), "--splits", splits_arg,
    ])
    with pytest.raises(SystemExit, match="refusing"):
        P.main()
    assert not out.exists()


def test_precompute_refuses_held_out_symlink(tmp_path, monkeypatch):
    link = tmp_path / "h1_link"
    link.symlink_to(ROOT / "targets" / "h1")
    monkeypatch.setattr("sys.argv", [
        "precompute_step7.py", "--programs", str(link / "programs.jsonl"),
        "--manifest", str(tmp_path / "manifest.json"), "--out", str(tmp_path / "out"),
    ])
    with pytest.raises(SystemExit, match="held-out"):
        P.main()


def test_eval_step7_refuses_untrained_value_stage_and_bad_store(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = make("nano5", CFG)
    # Full state_dict (leaf.* and value_q present!) with missing stage or stage="policy" must be refused when value_weight > 0.
    for extra in ({}, {"stage": "policy"}):
        ckpt = tmp_path / f"ckpt_{extra.get('stage', 'missing')}.pt"
        torch.save({"model": model.state_dict(), "preset": "nano5", "step": 1, **extra}, ckpt)
        monkeypatch.setattr("sys.argv", [
            "eval_step7.py", "--ckpt", str(ckpt), "--set", "seven",
            "--decoder", "beam", "--value-weight", "1.0", "--out", str(tmp_path / "o.jsonl"),
        ])
        with pytest.raises(SystemExit, match="stage"):
            E.main()

    # Identity and D55 also refuse missing/policy stage when value_weight > 0.
    ckpt_pol = tmp_path / "ckpt_pol.pt"
    torch.save({"model": model.state_dict(), "preset": "nano5", "step": 1, "stage": "policy"}, ckpt_pol)
    with pytest.raises(SystemExit, match="stage"):
        I9.main(["--ckpt", str(ckpt_pol), "--out", str(tmp_path / "i9_out"),
                 "--set", "seven", "--limit", "1", "--value-weight", "1.0", "--smoke"])
    with pytest.raises(SystemExit, match="stage"):
        D55.main(["--ckpt", str(ckpt_pol), "--store", str(tmp_path / "no_store"),
                  "--out", str(tmp_path / "d55_out"), "--smoke", "1"])

    # eval_step7 --set val_a512 refuses a store that fails manifest verification.
    ckpt_val = tmp_path / "ckpt_val.pt"
    torch.save({"model": model.state_dict(), "preset": "nano5", "step": 1, "stage": "value"}, ckpt_val)
    bad_store = tmp_path / "bad_store"
    Store(bad_store, create=True)
    (bad_store / "precompute_meta.json").write_text(json.dumps({"splits": ["val_a"]}))
    monkeypatch.setattr("sys.argv", [
        "eval_step7.py", "--ckpt", str(ckpt_val), "--set", "val_a512",
        "--store", str(bad_store), "--out", str(tmp_path / "e_out.jsonl"),
    ])
    with pytest.raises(SystemExit, match="refusing"):
        E.main()


def test_eval_step7_row_iou_is_full_precision(monkeypatch):
    prog = ir.load(ROOT / "examples" / "crate.yaml")
    exact_iou = 0.8499961234567
    monkeypatch.setattr(E, "build", lambda p, cfg: p)
    monkeypatch.setattr(E, "Target", lambda *a: object())
    monkeypatch.setattr(E, "score", lambda *a, **kw: {"iou_orbit": exact_iou, "failures": []})
    res = SimpleNamespace(finished=[(0.0, [None] * 4, prog)], tokens=[None] * 4, reason=None, dead={}, stats={})
    monkeypatch.setattr(E, "beam", lambda *a, **kw: res)
    row = E.beam_score(None, "crate", prog, CFG, B=1, K=1)
    assert row["iou"] == exact_iou
    assert row["iou_rank0"] == exact_iou
