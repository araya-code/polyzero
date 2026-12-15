"""actions_v1 head fields (step-7 review Q1 evidence (b)): tokens -> (class, residual) -> tokens on the seen sets.
Seen only: the 45, the 7, pilot kinds (never targets/h1|h2, R7)."""
import math
import sys
from pathlib import Path

import pytest

from polyzero.config import load_config
from polyzero.gen import registry
from polyzero.ir.canon import canonical
from polyzero.model import actions as A
from polyzero.model import fields as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from codec_bakeoff import _load, sources  # noqa: E402

CFG = load_config()
T = F.table()
C = F.codec_options(T)
PILOTS = ("fence_section", "pine_tree", "rocket", "treasure_chest")
SRCS = sources([k for k in PILOTS if k in registry()], 2)


def _close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def _restore(dec, tok):
    dec[0] = dict(tok[0])  # BEGIN carries the conditions (D, palette, budget), not head fields
    return dec


@pytest.fixture(scope="module")
def encoded():
    return [(name, A.encode(_load(src, CFG), CFG, c=C)) for name, src in SRCS]


def test_the_head_round_trip_is_identical(encoded):
    for name, tok in encoded:
        rows = F.flatten(tok, CFG)
        back = _restore(F.unflatten(rows, tok[0]["D"], CFG), tok)
        assert _close(back, tok), name
        assert canonical(A.decode(back, CFG, c=C), CFG) == canonical(A.decode(tok, CFG, c=C), CFG), name


def test_zeroed_head_residuals_are_the_codec_bins_only_decode(encoded):
    for name, tok in encoded:
        back = _restore(F.unflatten(F.zero_residuals(F.flatten(tok, CFG)), tok[0]["D"], CFG), tok)
        assert canonical(A.decode(back, CFG, c=C), CFG) == canonical(A.decode(tok, CFG, residuals=False, c=C), CFG), name


def test_every_class_is_in_range_and_every_residual_within_half_a_step(encoded):
    worst = 0.0
    for name, tok in encoded:
        for i, f, k, r in F.flatten(tok, CFG):
            assert isinstance(k, int) and k >= 0, (name, i, f)
            if r is not None:
                worst = max(worst, abs(r))
    assert worst <= 0.5 + 1e-9


def test_the_grammar_and_the_table_refuse_what_they_do_not_know(encoded):
    tok = encoded[0][1]
    with pytest.raises(ValueError):
        F.flatten(tok[:1] + tok[2:], CFG)  # PRIM straight after BEGIN
    bad = [dict(t) for t in tok]
    j = next(i for i, t in enumerate(bad) if t["t"] == "PART")
    bad[j]["mirror"] = "z"
    with pytest.raises(ValueError):
        F.flatten(bad, CFG)


def test_translate_classes_split_into_coarse_and_fine(encoded):
    fine = T["quant"]["translate"]["fine"]
    assert T["quant"]["translate"]["bins"] == 64 * fine
    rows = F.flatten(encoded[0][1], CFG)
    assert {f.rsplit(".", 1)[1] for _, f, _, _ in rows if "translate" in f} >= {"coarse", "fine"}
    assert all(k < fine for _, f, k, _ in rows if f.endswith(".fine"))


def test_field_names_are_unique_within_a_token(encoded):
    """The token-type row is "token": it once shared "type" with PRIM's prim type (masked by the round trip)."""
    for name, tok in encoded:
        seen = {}
        for i, f, _, _ in F.flatten(tok, CFG):
            assert f not in seen.setdefault(i, set()), (name, i, f)
            seen[i].add(f)
        assert all(next(iter([f for j, f, _, _ in F.flatten(tok, CFG) if j == i])) == "token" for i in seen)
