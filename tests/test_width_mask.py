"""D52 O1 width mask, rule B (model.width_mask; advisor 14 Dec evening): exact at the (bin, residual) level,
non-restrictive, one function set for dataset / training / decoder."""
import math

import pytest

from polyzero.model import width_mask as M
from polyzero.model.actions import DEFAULTS, Q

D = [0.3, 1.0, 1.7, 4.2]


@pytest.mark.parametrize("d", D)
def test_decoded_width_never_exceeds_wmax(d):
    lo, step, n = M.grid(d)
    for wmax in [0.0001, 0.00037, 0.0012, 0.0049, 0.021, 0.13, 0.5 * d, 10.0]:
        row = M.legal_bins(d, wmax)
        for k in range(n):
            for r in (-1.0, -step / 2, 0.0, step / 2, 1.0):
                w = M.decode_width(d, k, r, wmax)
                assert w <= wmax
                if row[k]:
                    assert w >= min(M.bottom4(d, k), M.floor4(wmax))


@pytest.mark.parametrize("d", D)
def test_every_4dp_width_below_wmax_is_expressible(d):
    """Non-restrictive: every 4-dp width in the decodable range and <= w_max keeps a legal bin and round-trips."""
    lo, step, n = M.grid(d)
    wmax = 0.37 * d
    for w in sorted({round(math.exp(lo + x * step / 7), 4) for x in range(-3, 7 * (n - 1) + 3)}):
        if w <= 0 or w > M.floor4(wmax) or w < M.bottom4(d, 0) or w > M.top4(d, n - 1):
            continue
        k, r = M.check_real(d, wmax, w)
        assert M.legal_bins(d, wmax)[k] and M.decode_width(d, k, r, wmax) == w


def test_rule_a_masks_a_real_width_rule_b_does_not():
    d, wmax = 1.0, 0.075
    w = 0.0675  # 0.90 w_max, as the 371 treasure_chest bevels
    k, _ = Q(d).log(w, DEFAULTS["length_bins"], DEFAULTS["length_range"])
    assert not M.legal_rule_a(d, wmax)[k]
    assert M.legal_bins(d, wmax)[k]


def test_real_width_outside_the_decodable_range_is_refused():
    d = 1.0
    with pytest.raises(ValueError):
        M.check_real(d, 10.0, 0.9)        # above 0.5 D e^{step/2}: the clipped residual cannot reach it
    with pytest.raises(ValueError):
        M.check_real(d, 10.0, 0.0001)     # below bottom4(0)


def test_real_width_above_wmax_is_refused():
    with pytest.raises(ValueError):
        M.check_real(1.0, 0.05, 0.06)


@pytest.mark.parametrize("wmax", [None, 0.0, 0.00009])
def test_no_legal_bin_is_signalled_never_an_all_masked_row(wmax):
    assert not M.op_legal(wmax)
    assert not any(M.legal_bins(1.0, wmax))
    with pytest.raises(ValueError):
        M.require_legal(1.0, wmax)


def test_extrude_inset_zero_is_always_legal():
    assert M.inset_field_legal(1.0, None)[0] is True


def test_decode_width_matches_the_codec():
    from polyzero.model.actions import decode, encode  # noqa: F401
    d = 1.3
    q = Q(d)
    for k in range(DEFAULTS["length_bins"]):
        for r in (-0.5, -0.05, 0.0, 0.07, 0.5):
            assert M.decode_width(d, k, r) == round(q.width_len({"sign": 1, "bin": (k, r)}, True), 4)


@pytest.mark.parametrize("d", D)
def test_max_residual_decodes_to_the_cap(d):
    q = Q(d)
    for wmax in [0.0013, 0.0071, 0.0333, 0.21 * d]:
        cap = M.floor4(wmax)
        for k, ok in enumerate(M.legal_bins(d, wmax)):
            if ok and M.decode_width(d, k, 0.0) > cap:
                w = round(q.width_len({"sign": 1, "bin": (k, M.max_residual(d, k, wmax))}, True), 4)
                assert w <= cap and w >= M.bottom4(d, k)
