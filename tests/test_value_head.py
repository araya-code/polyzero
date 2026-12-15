"""Q3 value head: the LeafHead reads the trunk memory detached (no policy parameter gets a gradient from the value
loss), and it can fit labels on a frozen trunk (overfit check on the crate's children)."""
from pathlib import Path

import numpy as np
import torch

from polyzero import ir
from polyzero.config import load_config
from polyzero.model import value_data as VD
from polyzero.model.brain_v1 import BrainV1
from polyzero.model.samples import collate, program_samples

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config()


def _batch(m, samples, ts):
    kids = [VD.expert_child(samples, t) for t in ts]
    b, _, _ = collate([k["parent"] for k in kids])
    child = {"open_feat": torch.as_tensor(np.stack([k["open"] for k in kids]), dtype=torch.float32),
             "open_state": torch.stack([m.open_state_of(k["open_rows"]) for k in kids]).detach(),
             "state": torch.as_tensor(np.stack([k["state"] for k in kids])), "target": b["target"],
             "palette": b["palette"]}
    return b, child


def test_value_loss_never_reaches_the_policy_and_fits():
    torch.manual_seed(0)
    samples, tokens = program_samples(ir.load(ROOT / "examples" / "crate.yaml"), CFG)
    m = BrainV1(CFG, d=64, layers=2, heads=4)
    ts = list(range(1, len(tokens) - 1))
    b, child = _batch(m, samples, ts)
    y = torch.tensor([t / len(tokens) for t in ts])
    _, _, h, pad = m(b)
    ((m.value(h, pad, child) - y) ** 2).mean().backward()
    for n, p in m.named_parameters():
        if n.startswith("leaf.") or n == "value_q":
            continue
        if n.startswith(("open_mix", "parts", "canvas", "kind")):
            continue  # the query encoders: frozen by the value stage (requires_grad False), not by detach
        assert p.grad is None or not p.grad.any(), n
    m.zero_grad()
    train = [p for n, p in m.named_parameters() if n.startswith("leaf.") or n == "value_q"]
    for n, p in m.named_parameters():
        p.requires_grad_(any(p is q for q in train))
    opt = torch.optim.Adam(train, 3e-3)
    with torch.no_grad():
        _, _, h, pad = m(b)
    first = None
    for _ in range(300):
        loss = ((m.value(h, pad, child) - y) ** 2).mean()
        first = float(loss) if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss) < 0.1 * first and float(loss) < 2e-3
