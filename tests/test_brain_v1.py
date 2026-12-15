"""BrainV1 (step-7 heads): teacher-forced loss overfits, and greedy decode with teacher-forced state then gives back
every target token's classes. The second part catches a selector that sees its own answer in training."""
from pathlib import Path

import numpy as np
import torch

from polyzero import ir
from polyzero.config import load_config
from polyzero.model.brain_v1 import BrainV1
from polyzero.model.samples import collate, program_samples

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config()


def test_overfit_then_greedy_gives_back_the_tokens():
    torch.manual_seed(0)
    samples = []
    for name in ("crate", "barrel"):
        samples += program_samples(ir.load(ROOT / "examples" / f"{name}.yaml"), CFG)[0]
    m = BrainV1(CFG, d=64, layers=2, heads=4)
    b, y, masks = collate(samples)
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(120):
        out = m.loss(b, y, masks)
        opt.zero_grad()
        out["total"].backward()
        opt.step()
    assert torch.isfinite(out["total"]) and float(out["total"]) < 0.05
    m.eval()
    for s in samples:
        mk = s["masks"]

        def mask_fn(typ, key, rows):
            if typ is None:
                return mk["token"]
            v = mk.get((typ, key))
            if v is not None and key == "parent":
                return np.concatenate([v[m.pmax:], v[:len(s["parts"])]])
            return v
        got = m.greedy_token(collate([s])[0], mask_fn)
        assert [(f, k) for f, k, _ in got] == [(f, k) for f, k, _ in s["y"]], s["i"]


def test_open_part_gru_incremental_equals_full_recompute():
    torch.manual_seed(1)
    m = BrainV1(CFG, d=32, layers=1, heads=4).eval()
    samples = program_samples(ir.load(ROOT / "examples" / "street_lamp.yaml"), CFG)[0]
    with torch.no_grad():
        state, prev = torch.zeros(m.d), []
        for s in samples:
            rows = s["open_rows"]
            if not rows:
                state, prev = torch.zeros(m.d), []
            else:
                if len(rows) == len(prev) + 1 and rows[:-1] == prev:
                    state = m.open_step(state, rows[-1])
                else:  # a new part: the first row is its PART token
                    assert len(rows) == 1
                    state = m.open_step(torch.zeros(m.d), rows[0])
                prev = rows
            assert torch.allclose(state, m.open_state_of(rows), atol=0, rtol=0), s["i"]


def test_no_held_out_path_in_the_model_code():
    """R7: nothing the brain trains or precomputes from names a held-out set."""
    for p in sorted((ROOT / "polyzero" / "model").glob("*.py")):
        text = p.read_text()
        assert "targets/h1" not in text and "targets/h2" not in text and "bench.heldout" not in text, p.name
