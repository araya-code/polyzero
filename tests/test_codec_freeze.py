"""D59 freeze hashes, role compatibility and field-table gate mutations."""
import copy
import hashlib
import json
import math
from pathlib import Path

import pytest
import yaml

from polyzero import ir
from polyzero.config import load_config
from polyzero.kernel import width_nf
from polyzero.model import actions as A, fields as F
from polyzero.model.precompute import unpack
from polyzero.model.roles import part_roles, regenerate
from polyzero.model.samples import expert_tokens
from scripts import build_dataset_v0 as B, precompute_step7 as P, value_labels as V
from scripts.codec_bakeoff import _load, sources

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config()
FREEZE = ROOT / "docs/m2/codec_freeze_v1.json"
FROZEN_FILES = (
    "docs/m2/actions_v1_fields.yaml",
    "polyzero/model/actions.py",
    "polyzero/model/fields.py",
    "polyzero/model/legality.py",
    "polyzero/model/normal_form.py",
    "polyzero/model/width_mask.py",
    "polyzero/model/samples.py",
    "polyzero/model/roles.py",
    "polyzero/kernel/width_nf.py",
    "scripts/role_vocab.py",
    "docs/m2/step6/role_vocab.json",
)
GEN_SAMPLE = (
    ("fence_section", "tiny", "varied", 2),
    ("pine_tree", "small", "hard", 1),
    ("rocket", "tiny", "plain", 0),
    ("treasure_chest", "small", "varied", 3),
    ("market_stall", "medium", "varied", 5),
)


def test_freeze_hashes_and_vocab():
    frozen = json.loads(FREEZE.read_text())
    assert frozen["version"] == 1
    observed = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in FROZEN_FILES}
    cfg_json = json.dumps(CFG["model"]["actions_v1"], sort_keys=True, separators=(",", ":")).encode()
    observed["model.actions_v1"] = hashlib.sha256(cfg_json).hexdigest()
    assert observed == frozen["sha256"]
    t = F.table()
    assert t["version"] == 1 and t["frozen"] is True
    measurement = json.loads((ROOT / FROZEN_FILES[-1]).read_text())
    assert t["roles"] == measurement["roles"]
    assert t["roles"] == ["other"] + sorted(role for role, kinds in measurement["kinds_per_role"].items()
                                            if role != "other" and len(kinds) >= 3)


def test_default_table_sha_is_enforced_after_cache_warmup(tmp_path, monkeypatch):
    tbl = tmp_path / "table.yaml"
    cfg = tmp_path / "default.yaml"
    tbl.write_bytes(F.TABLE.read_bytes())
    cfg.write_text(yaml.safe_dump({"model": {"actions_v1": {
        "table": tbl.name, "table_sha256": hashlib.sha256(tbl.read_bytes()).hexdigest(),
    }}}))
    monkeypatch.setattr(F, "ROOT", tmp_path)
    monkeypatch.setattr(F, "TABLE", tbl)
    monkeypatch.setattr(F, "DEFAULT_PATH", cfg)
    assert F.table()["version"] == 1
    tbl.write_bytes(tbl.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        F.table()


@pytest.mark.parametrize(("c", "expected"), [
    (None, "34a0e5fe8fff0bf18bc611cad287b899bf8fbd215af6ffbe3582512e7d201526"),
    (F.codec_options(F.table()), "2a9752c2be1df60f578531cdf1b2f13543534dca56c0935ba8bc1b6bc8659a00"),
], ids=["original-defaults", "explicit-W256"])
def test_role_free_tokens_match_d0ef2e9(c, expected):
    # Digests of [source name, tokens] JSON lines produced by d0ef2e9:polyzero/model/actions.py.
    seen = sources([], 0)
    assert len(seen) == 52
    jobs = seen + [("/".join(map(str, src)), ("gen", *src)) for src in GEN_SAMPLE]
    digest = hashlib.sha256()
    for name, src in jobs:
        tokens = A.encode(_load(src, CFG), CFG, c=c)
        assert all(tok["role"] == "other" for tok in tokens if tok["t"] == "PART"), name
        digest.update(json.dumps([name, tokens], separators=(",", ":"), allow_nan=False).encode() + b"\n")
    assert digest.hexdigest() == expected


def test_precompute_keeps_exact_blueprint_roles_through_reencode(monkeypatch):
    job = ("rocket", "tiny", "plain", 0)
    prog, blueprint = regenerate(*job, CFG)
    vocab = F.table()["roles"]
    nf, _, _ = width_nf.normalise(prog, CFG, check=False)
    roles = part_roles(nf, blueprint)
    assert "other" in roles.values() and any(role != "other" for role in roles.values())
    old = A.encode(nf, CFG, roles=roles)
    expected = [tok["role"] for tok in old if tok["t"] == "PART"]
    tokens, _ = expert_tokens(nf, CFG, roles=roles)
    assert [tok["role"] for tok in tokens if tok["t"] == "PART"] == expected
    monkeypatch.setattr(P, "_CFG", CFG)
    row = dict(zip(("kind", "budget", "preset", "seed"), job), hash=ir.canonical_hash(nf, CFG))
    _, rec, arrays, error, _ = P.one(row)
    assert error is None
    assert [vocab[k] for s in unpack(rec, arrays) for field, k, _ in s["y"] if field == "role"] == expected

    blueprint.parts[0].role = "BODY"
    assert part_roles(nf, blueprint)[blueprint.parts[0].name] == "other"
    blueprint.parts[0].name += "_mismatch"
    with pytest.raises(AssertionError, match="part names differ"):
        part_roles(nf, blueprint)


def test_part_sibling_inherits_the_expert_role():
    from random import Random

    prog = ir.load(ROOT / "examples/crate.yaml")
    roles = {p.name: "body" for p in prog.parts}
    original = A.encode(prog, CFG, roles=roles)
    c = F.codec_options(F.table())
    tokens, _ = expert_tokens(prog, CFG, c, roles=roles)
    i = next(i for i, tok in enumerate(original) if tok["t"] == "PART")
    draws = iter([dict(original[i], role="wall"), dict(original[i], role="wall", mirror="x")])

    class Draw:
        def token(self, *args):
            return next(draws, None)

    sibling, = list(V._same_siblings(original, i, Draw(), Random(0), CFG))
    assert sibling[i]["role"] == "body"
    assert V._convert(sibling, i, tokens, CFG, c)["role"] == "body"


def _box(size):
    return ir.Program("d59", 1, ["#FFFFFF"], "tiny", [
        ir.Part("base", [ir.Op("prim", {"type": "box", "size": size})]),
    ])


@pytest.fixture
def codec_check(monkeypatch):
    monkeypatch.setattr("polyzero.judge.checks.check", lambda *a, **kw: [])
    monkeypatch.setattr("polyzero.judge.hidden.measure", lambda *a, **kw: {"shell": 0.1})
    return lambda prog: B._check_frozen_codec(prog, CFG, [])


def test_old_angle_table_drops_a_radial_array(monkeypatch, codec_check):
    prog = _box([0.2, 0.2, 0.2])
    prog.parts[0].ops.extend([
        ir.Op("xform", {"translate": [0.5, 0.0, 0.0]}),
        ir.Op("array", {"mode": "radial", "count": 3, "axis": "z", "angle": 90.0}),
    ])
    assert codec_check(prog) is None
    old = copy.deepcopy(F.table())
    old["tokens"]["ARRAY"]["fields"]["angle"]["classes"] = [360.0]
    monkeypatch.setattr(F, "table", lambda path=None: old)
    assert codec_check(prog) == "codec:table"


def test_size_below_the_frozen_floor_has_an_out_of_range_residual(codec_check):
    assert codec_check(_box([0.01, 2.0, 20.0])) == "codec:residual"


@pytest.mark.parametrize("stream", [1, 2], ids=["encoded", "reencoded"])
@pytest.mark.parametrize("steps", [1e-6, None], ids=["over-tolerance", "one-ulp"])
def test_roundtrip_residual_mutation(monkeypatch, codec_check, stream, steps):
    prog = _box([0.2, 0.3, 0.4])
    recovered = F.unflatten
    calls = 0

    def mutate(rows, d, cfg):
        nonlocal calls
        calls += 1
        tokens = recovered(rows, d, cfg)
        if calls == stream:
            prim = next(tok for tok in tokens if tok["t"] == "PRIM")
            k, r = prim["size"][0]
            step = F.Steps(d, F.codec_options(F.table()), cfg).size
            prim["size"][0] = (k, math.nextafter(r, math.inf) if steps is None else r + steps * step)
        return tokens

    monkeypatch.setattr(F, "unflatten", mutate)
    assert codec_check(prog) == (None if steps is None else "codec:table")
    assert calls >= stream
