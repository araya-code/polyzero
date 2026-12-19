"""D59 role handling in policy decoding and regression NLL."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from polyzero import ir
from polyzero.config import load_config
from polyzero.model import fields as F
from polyzero.model.brain_v1 import BrainV1, hkey
from polyzero.model.samples import collate, program_samples
from scripts import r6_gate
from scripts.train_step7 import evaluate

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config()
PART = F.TYPES.index("PART")
ROLE = hkey("PART", "role")


@pytest.fixture(scope="module")
def crate_samples():
    return program_samples(ir.load(ROOT / "examples" / "crate.yaml"), CFG)[0]


def tiny_brain(seed):
    torch.manual_seed(seed)
    return BrainV1(CFG, d=16, layers=1, heads=4).eval()


@pytest.mark.parametrize(("second_logit", "best_role"), [(1.01, 2), (1.0, 1)], ids=["near-tie", "tie"])
@torch.no_grad()
def test_role_never_splits_the_beam(crate_samples, second_logit, best_role):
    model = tiny_brain(0)
    b, _, _ = collate(crate_samples[:1])
    role_head = model.heads[ROLE]
    role_head.weight.zero_()
    role_head.bias[:3] = torch.tensor([10.0, 1.0, second_logit])
    colour_head = model.heads[hkey("PART", "colour")]
    colour_head.weight.zero_()
    colour_head.bias[:2] = torch.tensor([1.0, 0.0])
    role_mask = torch.zeros(role_head.out_features, dtype=torch.bool)
    role_mask[1:3] = True
    masks = {
        "token": torch.arange(len(F.TYPES)) == PART,
        "parent": torch.tensor([True, False]),
        "colour": torch.arange(colour_head.out_features) < 2,
        "role": role_mask,
        "mirror": torch.tensor([True, False, False]),
    }

    def mask_fn(typ, key, rows):
        return masks[key]

    choices, trunk = model.topk_tokens(b, mask_fn, k=4)
    without_role = {tuple(row for row in rows if row[0] != "role") for rows, _ in choices}
    assert len(choices) == len(without_role) == 2
    colour_lp = torch.log_softmax(colour_head.bias[:2], dim=0)
    for colour, (rows, lp) in enumerate(choices):
        assert rows == [("token", PART, None), ("parent", model.pmax, None), ("colour", colour, None),
                        ("role", best_role, None), ("mirror", 0, None)]
        assert lp == pytest.approx(float(colour_lp[colour]))

    masks["role"].fill_(False)
    assert model.topk_tokens(b, mask_fn, k=4, trunk=trunk)[0] == []


@torch.no_grad()
def test_greedy_keeps_legacy_part_rows_but_drops_role_score(crate_samples):
    sample = crate_samples[0]
    b, _, _ = collate([sample])
    masks = sample["masks"]

    def mask_fn(typ, key, rows):
        if typ is None:
            return masks["token"]
        mask = masks.get((typ, key))
        if key == "parent":
            return np.concatenate([mask[-1:], mask[:b["parts"].shape[1]]])
        return mask

    for seed in (0, 11, 23):
        model = tiny_brain(seed)
        trunk = model(b)
        s, keys, _, _ = trunk
        h = model.field_state(s, "PART")
        logits = {"token": model.token_head(s)[0], "parent": model.pointer_logits(h, keys, b["part_pad"])[0]}
        for key in ("colour", "role", "mirror"):
            logits[key] = model.field_logits(h, "PART", key)[0][0]

        # Legacy k=1 chooses the first maximum after masking and log-softmax for every PART field.
        legacy_rows, terms = [], {}
        for key, values in logits.items():
            mask = mask_fn(None if key == "token" else "PART", key, legacy_rows)
            if mask is not None:
                values = values.masked_fill(~torch.as_tensor(mask), float("-inf"))
            probs = torch.log_softmax(values, dim=0)
            cls = int(probs.argmax())
            terms[key] = float(probs[cls])
            if key == "parent":
                cls = model.pmax if cls == 0 else cls - 1
            legacy_rows.append((key, cls, None))

        greedy_rows = model.greedy_token(b, mask_fn)
        assert json.dumps(greedy_rows).encode() == json.dumps(legacy_rows).encode()
        [(rows, lp)], _ = model.topk_tokens(b, mask_fn, k=1, trunk=trunk)
        assert rows == greedy_rows
        assert lp == sum(term for key, term in terms.items() if key != "role")


def test_r6_nll_excludes_role_while_training_still_learns_it(crate_samples, tmp_path, monkeypatch):
    samples = crate_samples[:2]  # first PART and its PRIM, so only one of two positions has a role target
    model = tiny_brain(29)
    b, y, masks = collate(samples)
    with torch.no_grad():
        s = model(b)[0]
        logits, _ = model.field_logits(model.field_state(s, "PART"), "PART", "role")
        role_target = int(y["fields"][("PART", "role")][0][0])
        role_nll = -float(torch.log_softmax(logits[0], dim=0)[role_target])
    full_nll = evaluate(model, samples, torch.device("cpu"), batch=len(samples), bf16=False)

    checkpoint = tmp_path / "policy.pt"
    torch.save({"preset": "tiny", "model": model.state_dict()}, checkpoint)
    monkeypatch.setattr(r6_gate, "make", lambda preset, cfg: tiny_brain(30))
    monkeypatch.setattr(r6_gate, "decode_score", lambda *args: {"iou": 0.5})
    report = r6_gate.measure(checkpoint, CFG, samples, [("crate", None)], None)
    assert report["nll"] == pytest.approx(full_nll - role_nll / len(samples))

    model.loss(b, y, masks)["total"].backward()
    assert torch.count_nonzero(model.heads[ROLE].bias.grad) > 0
