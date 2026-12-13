"""M2 step 3: PolyBrain v0 skeleton shapes, padding, pointer null slot and preset sizes (random weights)."""
import torch

from polyzero.config import load_config
from polyzero.model.brain import PRESETS, RESIDUALS, example_inputs, fields, make, n_params

CFG = load_config()


def test_presets_span_the_nano_range():
    sizes = [n_params(make(p, CFG)) / 1e6 for p in PRESETS]
    assert sizes == sorted(sizes) and 4 <= sizes[0] and sizes[-1] <= 16, sizes


def test_fields_follow_the_config():
    f = fields(CFG)
    assert f["segments"] == (1, 14) and f["translate_coarse"] == (3, 64) and f["rotate"] == (3, 48)


def test_heads_and_padding():
    torch.manual_seed(0)
    m = make("nano5", CFG).eval()
    x = example_inputs(m, 3, 48)
    with torch.inference_mode():
        out = m(*x)
    for name, (axes, n) in fields(CFG).items():
        assert out["policy"][name].shape == ((3, axes, n) if axes > 1 else (3, n)), name
    assert out["residual"].shape == (3, RESIDUALS)
    assert out["pointer"].shape == (3, 49) and torch.isfinite(out["pointer"][:, 0]).all()  # slot 0 = root/null
    assert torch.isinf(out["pointer"][:, 37:]).all()  # padded parts 36.. -> slots 37..
    assert ((out["value"] > 0) & (out["value"] < 1)).all()
    parts, mask, canvas, cond, pal, pal_mask = x
    junk, junk_pal = parts.clone(), pal.clone()
    junk[:, 36:], junk_pal[:, 5:] = 100.0, 0.5  # padded tokens must not change any output
    with torch.inference_mode():
        again = m(junk, mask, canvas, cond, junk_pal, pal_mask)
    assert torch.allclose(out["value"], again["value"], atol=1e-5)
    assert torch.allclose(out["policy"]["size"], again["policy"]["size"], atol=1e-5)
