"""Value children (Q3): with the expert's own token as the sibling, a child is exactly the policy sample at t + 1
(the search path decode_v1.prefix_inputs, and the store path value_data.pack/unpack rebuilt from the parent)."""
from pathlib import Path

import numpy as np
import pytest

from polyzero import ir
from polyzero.config import load_config
from polyzero.model import value_data as VD
from polyzero.model.decode_v1 import TargetInfo
from polyzero.model.samples import program_samples

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config()
EXAMPLES = sorted((ROOT / "examples").glob("[0-9a-z]*.yaml"))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_expert_sibling_child_is_the_next_policy_sample(path):
    prog = ir.load(path)
    samples, tokens = program_samples(prog, CFG)
    tgt = TargetInfo.of(prog, CFG)
    labels = []
    for t in range(1, len(tokens) - 1):
        c = VD.child_inputs(tokens, t, tokens[t], tgt, CFG)
        nxt = samples[t]
        assert nxt["i"] == t + 1
        assert np.array_equal(c["open"], nxt["open"]) and c["open_rows"] == nxt["open_rows"], (path.stem, t)
        assert np.array_equal(c["state"], nxt["state"]), (path.stem, t)
        rows = VD.token_rows(tokens[:t], tokens[t], CFG)
        assert VD.child_open_rows(samples[t - 1]["open_rows"], rows) == nxt["open_rows"], (path.stem, t)
        labels.append({"t": t, "sibling": tokens[t], "label": 0.5, "class": "same_op", "kind": "same"})
        if tokens[t - 1]["t"] == "POSE":
            labels.append({"t": t, "sibling": {"t": "END"}, "label": 0.25, "class": "new_part", "kind": "early_end"})
    rec, arrays = VD.pack(labels, tokens, tgt, CFG, {s["i"]: s["state"] for s in samples})
    got = VD.unpack(rec, arrays, samples)
    assert len(got) == len(labels)
    for g, lab in zip(got, labels):
        if lab["kind"] == "early_end":
            assert g["open_rows"] == [] and not g["open"].any()
            assert np.array_equal(g["state"], samples[lab["t"] - 1]["state"])
            continue
        ref = VD.expert_child(samples, lab["t"])
        assert np.array_equal(g["open"], ref["open"].astype(np.float32)) and g["open_rows"] == ref["open_rows"]
        assert np.array_equal(g["state"], ref["state"]) and g["label"] == 0.5


def test_distinct_pose_siblings_keep_distinct_canvases():
    from copy import deepcopy

    from polyzero.model import actions as A, fields as F

    prog = ir.load(ROOT / "examples" / "crate.yaml")
    samples, tokens = program_samples(prog, CFG)
    tgt = TargetInfo.of(prog, CFG)
    t = next(i for i, tok in enumerate(tokens) if tok["t"] == "POSE")
    sibling_a, sibling_b = deepcopy(tokens[t]), deepcopy(tokens[t])
    q = A.Q(tokens[0]["D"], F.codec_options(F.table()))
    sibling_a["translate"] = q.vlin([-0.25, 0., 0.])
    sibling_b["translate"] = q.vlin([0.25, 0., 0.])
    labels = [{"t": t, "sibling": sib, "label": .5, "class": "pose", "kind": "same"}
              for sib in (sibling_a, sibling_b)]
    rec, arrays = VD.pack(labels, tokens, tgt, CFG, {s["i"]: s["state"] for s in samples})
    children = VD.unpack(rec, arrays, samples)
    for label, child in zip(labels, children, strict=True):
        fresh = VD.child_inputs(tokens, t, label["sibling"], tgt, CFG)
        assert np.array_equal(child["state"], fresh["state"])
    assert not np.array_equal(children[0]["state"], children[1]["state"])
