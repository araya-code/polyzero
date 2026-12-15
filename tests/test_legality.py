"""Step-7 change 4: one legality module. The real token is always legal (seen sets); known-illegal moves are masked."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from polyzero.config import load_config
from polyzero.gen import registry
from polyzero.model import actions as A
from polyzero.model import fields as F
from polyzero.model import legality as L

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
