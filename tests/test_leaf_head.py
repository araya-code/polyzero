"""D50 leaf round (3): LeafHead.forward_shared (parent memory K/V computed once for the K children of an expansion)
is the same function as the reference forward: values within 1e-5 and the same ranking of the K children."""
import pytest
import torch

from polyzero.model.brain import PRESETS
from polyzero.model.leaf import LeafHead


@pytest.mark.parametrize("preset", sorted(PRESETS))
@pytest.mark.parametrize("pad", [False, True])
def test_shared_memory_head_matches_reference(preset, pad):
    torch.manual_seed(0)
    d, _, heads = PRESETS[preset]
    head = LeafHead(d, heads).eval()
    for p in head.parameters():  # non-trivial biases / norms
        p.data.add_(0.05 * torch.randn_like(p))
    k, lq, lm = 16, 18, 126
    mem = torch.randn(1, lm, d)
    q = torch.randn(k, lq, d)
    mem_pad = torch.zeros(1, lm, dtype=torch.bool)
    if pad:
        mem_pad[0, 100:] = True
    with torch.inference_mode():
        ref = head(q, mem.expand(k, -1, -1), mem_pad.expand(k, -1))
        got = head.forward_shared(q, head.memory_kv(mem), mem_pad)
    assert got.shape == ref.shape == (k, 1)
    assert (got - ref).abs().max().item() < 1e-5
    assert torch.equal(got.argsort(dim=0), ref.argsort(dim=0))
