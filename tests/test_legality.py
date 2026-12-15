"""Step-7 change 4: one legality module. The real token is always legal (seen sets); known-illegal moves are masked."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from polyzero import ir
from polyzero.config import load_config
from polyzero.gen import registry
from polyzero.ir.schema import Op, Part, Program
from polyzero.model import actions as A
from polyzero.model import decode_v1 as D
from polyzero.model import fields as F
from polyzero.model import legality as L
from polyzero.model.brain_v1 import BrainV1, hkey
from polyzero.model.precompute import pack, unpack
from polyzero.model.samples import collate, program_samples

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from codec_bakeoff import _load, sources  # noqa: E402

CFG = load_config()
T = F.table()
C = F.codec_options(T)
SRCS = sources([k for k in ("fence_section", "pine_tree", "rocket", "treasure_chest") if k in registry()], 2)


@pytest.fixture(scope="module")
def encoded():
    return [(n, A.encode(_load(s, CFG), CFG, c=C)) for n, s in SRCS]


def test_the_real_token_is_always_legal(encoded):
    for name, tok in encoded:
        assert L.check_tokens(tok, T, CFG) == [], name


def test_known_illegal_moves_are_masked(encoded):
    tok = encoded[0][1]
    assert L.next_types([], T)[F.TYPES.index("BEGIN")] and L.next_types([], T).sum() == 1
    j = next(i for i, x in enumerate(tok) if x["t"] == "PART")
    m = L.field_mask(tok[:j], "PART", "parent", T)
    assert m[T["parts_max"]] and not m[:T["parts_max"]].any()  # the first part is a root
    m = L.field_mask(tok[:j], "PART", "colour", T)
    assert m.sum() == min(len(tok[0]["palette"]), T["palette_max"])
    full = [tok[0]] + [{"t": "PART"}, {"t": "PRIM"}, {"t": "POSE"}] * T["parts_max"]
    assert not L.next_types(full, T)[F.TYPES.index("PART")] and L.next_types(full, T)[F.TYPES.index("END")]
    pre = [tok[0], {"t": "PART"}, {"t": "PRIM"}, {"t": "PRE"}]
    assert not L.next_types(pre, T)[F.TYPES.index("POSE")]
    assert L.next_types(pre + [{"t": "ARRAY"}], T)[F.TYPES.index("POSE")]


def test_width_fields_follow_rule_b():
    d = 1.0
    m = L.field_mask([], "OP", "width", T, d=d, wmax=0.01, c=C, kind="bevel")
    assert 0 < m.sum() < len(m) and m[0]
    assert L.field_mask([], "OP", "width", T, d=d, c=C, kind="bevel").all()
    with pytest.raises(ValueError):
        L.field_mask([], "OP", "width", T, d=d, wmax=0.0, c=C, kind="bevel")


def test_masked_log_softmax():
    x = torch.zeros(2, 3)
    m = np.array([[True, False, True], [False, True, False]])
    y = L.masked_log_softmax(x, m)
    assert torch.isinf(y[0, 1]) and torch.allclose(y[1, 1], torch.tensor(0.0))
    with pytest.raises(ValueError):
        L.masked_log_softmax(x, np.zeros((2, 3), bool))


def test_tier_copies_rule_masks_part_parent_and_mirror():
    """ir.validator counts a part as 2 ** (distinct x/y mirror axes on its chain) against the tier's max_parts
    (tiny = 12): the masks never allow a prefix the validator would reject."""
    from polyzero.model import legality as L
    t = F.table()
    head = {"t": "BEGIN", "D": 1.0, "palette": ["#ffffff"], "budget": "tiny"}

    def part(parent, mirror):
        return [{"t": "PART", "parent": parent, "colour": 0, "role": 0, "mirror": mirror}, {"t": "PRIM"},
                {"t": "POSE"}]
    pre = [head] + sum((part(None, "x") for _ in range(5)), []) + part(None, "none")  # 5 * 2 + 1 = 11 copies
    assert L.mirror_axes(pre)[1] == 11
    assert L.next_types(pre, t)[F.TYPES.index("PART")]  # one more plain part fits (12)
    cls = F.classes(t, t["tokens"]["PART"]["fields"]["mirror"])
    m = L.field_mask(pre, "PART", "mirror", t, parent=t["parts_max"])
    assert [bool(m[cls.index(c)]) for c in ("none", "x", "y")] == [True, False, False]
    p = L.field_mask(pre, "PART", "parent", t)
    assert not p[0] and p[5] and p[t["parts_max"]]  # under a mirrored part a child counts 2: 13 > 12
    full = pre + part(None, "none")
    assert not L.next_types(full, t)[F.TYPES.index("PART")]


@torch.no_grad()
def test_mirror_follows_chosen_parent_through_store_and_loss():
    # Ten copies already. Only a new axis under a mirrored parent would exceed tiny's twelve.
    def box(size):
        return [Op("prim", {"type": "box", "size": [size] * 3})]

    parts = [Part(f"base{i}", box(1), mirror="x") for i in range(5)] + [Part("tip", box(0.2), "base0")]
    prog = Program("tier", 1, ["#ffffff"], "tiny", parts)
    samples, tokens = program_samples(prog, CFG)
    s = [s for s in samples if tokens[s["i"]]["t"] == "PART"][-1]
    prefix = tokens[:s["i"]]
    assert L.mirror_axes(prefix)[1] == 10
    key = ("PART", "mirror")
    want = [True, True, False]  # none, x, y
    assert s["masks"][key].tolist() == want
    fn = D.mask_fn_for(prefix, s, CFG, T, T["parts_max"])
    assert fn(*key, s["y"][:-1]).tolist() == want
    assert fn(*key, [("parent", T["parts_max"], None)]).all()

    restored = unpack(*pack(samples, tokens))[s["i"] - 1]
    assert restored["masks"][key].tolist() == want
    model = BrainV1(CFG, d=32, layers=1, heads=4).eval()
    head = model.heads[hkey(*key)]
    head.weight.zero_()
    head.bias[:] = torch.tensor([0., 0., 10.])
    masked = model.loss(*collate([restored]))["per_token_nll"]
    # The earlier smoke store has no mirror mask. It still loads with the old unmasked loss.
    for sample in samples:
        sample["masks"].pop(key, None)
    old = unpack(*pack(samples, tokens))[s["i"] - 1]
    assert key not in old["masks"]
    assert model.loss(*collate([old]))["per_token_nll"] > masked + 9


@torch.no_grad()
def test_no_legal_width_drops_only_that_variant(monkeypatch):
    model = BrainV1(CFG, d=32, layers=1, heads=4).eval()
    tgt = D.TargetInfo.of(ir.load(ROOT / "examples/crate.yaml"), CFG)
    # Force OP inset first, taper second. Keep both variants in the field beam until width.
    for p in model.parameters():
        p.zero_()
    for head in model.heads.values():
        head.bias[0] = 100
    for i in range(3):
        model.heads[hkey("PRIM", f"size[{i}]")].bias[200] = 200
    model.token_head.bias[F.TYPES.index("OP")] = 100
    kinds = F.classes(T, T["tokens"]["OP"]["fields"]["kind"])
    model.heads[hkey("OP", "kind")].bias[kinds.index("inset")] = 101
    monkeypatch.setattr(D, "op_wmax", lambda *args: (0.0001, {}))
    softmax = torch.log_softmax

    def checked(logits, *args, **kwargs):
        assert torch.isfinite(logits).any(), "all-masked softmax"
        return softmax(logits, *args, **kwargs)

    monkeypatch.setattr(torch, "log_softmax", checked)
    got, tokens, why = D.greedy(model, tgt, CFG, max_tokens=6)
    assert got is None and why == "max_tokens"  # inset has no legal width: the best legal token (taper) wins
    assert [x["t"] for x in tokens] == ["BEGIN", "PART", "PRIM", "OP", "OP", "OP"]
    assert all(x["kind"] == "taper" for x in tokens[3:])
    with monkeypatch.context() as m:
        m.setattr(D, "FALLBACK_K", 1)
        got, tokens, why = D.greedy(model, tgt, CFG, max_tokens=6)
    assert got is None and why == "mask:no_legal_token"
    tokens = tokens[:3]
    assert [x["t"] for x in tokens] == ["BEGIN", "PART", "PRIM"]
    s = D.prefix_inputs(tokens, tgt, CFG)
    fn = D.mask_fn_for(tokens, s, CFG, T, model.pmax)
    b = collate([dict(s, y=[("token", 0, None)], masks={"token": fn(None, "token", [])},
                      first=False, n_parts=1)])[0]
    choices, trunk = model.topk_tokens(b, fn, 1)
    assert choices == [] and len(trunk) == 4
    with pytest.raises(ValueError, match="no legal token"):
        model.greedy_token(b, fn)
    other, _ = model.topk_tokens(b, fn, 2, trunk)
    assert other and all(np.isfinite(lp) and ("kind", kinds.index("taper"), None) in rows for rows, lp in other)
    monkeypatch.setattr(D, "op_wmax", lambda *args: (None, {"raise": "bad_op"}))
    assert model.topk_tokens(b, fn, 1, trunk)[0] == []
    # An empty selection is a kernel no-op, so its widths stay open.
    monkeypatch.setattr(D, "op_wmax", lambda *args: (None, {"empty": 1}))
    rows = model.topk_tokens(b, fn, 1, trunk)[0][0][0]
    assert ("kind", kinds.index("inset"), None) in rows
