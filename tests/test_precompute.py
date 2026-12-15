"""Step-7 precompute: a program's record unpacks to the same samples program_samples gives (features as float32,
what collate feeds the model), so training from the store = training from the reference function."""
from pathlib import Path

import numpy as np
import pytest

from polyzero import ir
from polyzero.config import load_config
from polyzero.model.precompute import pack, unpack
from polyzero.model.samples import program_samples

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config()


def _same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype.kind == "f" or b.dtype.kind == "f":
            return a.shape == b.shape and np.array_equal(a.astype(np.float32), b.astype(np.float32))
        return a.shape == b.shape and np.array_equal(a, b)
    if isinstance(a, float) and isinstance(b, float):
        return a == b
    return a == b


@pytest.mark.parametrize("name", ["crate", "street_lamp", "watchtower", "well"])
def test_record_unpacks_to_the_reference_samples(name):
    samples, tokens = program_samples(ir.load(ROOT / "examples" / f"{name}.yaml"), CFG)
    rec, arrays = pack(samples, tokens)
    got = unpack(rec, arrays)
    assert len(got) == len(samples)
    for a, b in zip(samples, got):
        assert _same(a, b), (name, a["i"], [k for k in a if not _same(a[k], b[k])])
