"""Search == training: the model's inputs built from a token prefix alone (decode_v1.prefix_inputs, what step 8 and
STOP D have) equal samples.program_samples (the precompute's reference) at every expert position; the legality masks
too. And free-running greedy decode of an overfit model gives the expert's tokens back."""
from pathlib import Path

import numpy as np
import pytest
import torch

from polyzero import ir
from polyzero.config import load_config
from polyzero.model import fields as F
from polyzero.model.brain_v1 import BrainV1
from polyzero.model.decode_v1 import TargetInfo, greedy, mask_fn_for, prefix_inputs
from polyzero.model.samples import collate, program_samples

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config()
EXAMPLES = sorted((ROOT / "examples").glob("[0-9a-z]*.yaml"))
KEYS = ("parts", "parents", "open", "open_rows", "state", "target", "palette", "pal_n", "budget", "logd")


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_prefix_inputs_equal_the_training_samples(path):
    prog = ir.load(path)
    samples, tokens = program_samples(prog, CFG)
    tgt = TargetInfo.of(prog, CFG)
    assert tgt.begin == tokens[0]
    t, cache = F.table(), {}
    for s in samples:
        got = prefix_inputs(tokens[:s["i"]], tgt, CFG, t, cache)
        for k in KEYS:
            a, b = s[k], got[k]
            ok = np.array_equal(np.asarray(a), np.asarray(b)) if isinstance(a, np.ndarray) else a == b
            assert ok, (path.stem, s["i"], k)
        fn = mask_fn_for(tokens[:s["i"]], got, CFG, t, t["parts_max"])
        assert np.array_equal(fn(None, "token", []), s["masks"]["token"])
        typ = F.TYPES[s["y"][0][1]]
        if typ == "PART":
            assert ("PART", "mirror") in s["masks"]
        for (ty, key), m in [(k, v) for k, v in s["masks"].items() if k != "token"]:
            want = np.asarray(m, bool)
            if key == "parent":  # legality layout (part k at k, root at parts_max) -> the model's (root first)
                want = np.concatenate([want[t["parts_max"]:], want[:len(s["parts"])]])
            got_m = fn(ty, key, s["y"][1:])
            assert got_m is not None and np.array_equal(np.asarray(got_m, bool), want), (path.stem, s["i"], typ, key)


def test_free_running_greedy_rebuilds_the_overfit_program():
    torch.manual_seed(0)
    prog = ir.load(ROOT / "examples" / "crate.yaml")
    samples, tokens = program_samples(prog, CFG)
    m = BrainV1(CFG, d=64, layers=2, heads=4)
    b, y, masks = collate(samples)
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(150):
        out = m.loss(b, y, masks)
        opt.zero_grad()
        out["total"].backward()
        opt.step()
    m.eval()
    got, toks, why = greedy(m, TargetInfo.of(prog, CFG), CFG)
    assert why is None
    assert [x["t"] for x in toks] == [x["t"] for x in tokens]
    assert F.flatten(toks, CFG) and [(i, f, k) for i, f, k, _ in F.flatten(toks, CFG)] == \
        [(i, f, k) for i, f, k, _ in F.flatten(tokens, CFG)]


def test_equal_lids_keep_the_order_of_the_decoded_parts():
    from polyzero.ir.schema import Op, Part, Program

    def lid(name, x, colour):
        ops = [Op("prim", {"type": "box", "size": [0.3, 0.76, 0.04]})]
        if x > 0:
            ops.append(Op("xform", {"translate": [0.05, 0., 0.]}))
        ops.append(Op("xform", {"translate": [x if x < 0 else 0.15, 0., 0.9]}))
        return Part(name, ops, "body", colour, 0, "none")

    crate = ir.load(ROOT / "examples" / "crate.yaml")
    program = Program("two_lids", 1, crate.palette, "tiny",
                      [crate.parts[0], lid("left", -0.2, 0), lid("right", 0.2, 0)])
    samples, tokens = program_samples(program, CFG)
    tgt = TargetInfo.of(program, CFG)
    for sample in samples:
        decoded = prefix_inputs(tokens[:sample["i"]], tgt, CFG)
        assert np.array_equal(sample["parts"], decoded["parts"])
        assert np.array_equal(sample["state"], decoded["state"])
