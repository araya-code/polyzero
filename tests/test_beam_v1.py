"""Token beam invariants and D44(11) identity on the seven examples."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from polyzero import ir
from polyzero.config import load_config
from polyzero.ir.schema import IRError
from polyzero.kernel import build
from polyzero.kernel.build import BuildCache
from polyzero.kernel.mesh import KernelError
from polyzero.model import decode_v1 as D
from polyzero.model import fields as F
from polyzero.model.brain_v1 import BrainV1
from polyzero.model.samples import collate, program_samples
from scripts import eval_step7 as E

CFG = load_config()
T = F.table()
EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").glob("[0-9a-z]*.yaml"))


@pytest.fixture(scope="module", autouse=True)
def cpu4():
    old = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope="module")
def seven():
    assert len(EXAMPLES) == 7
    programs = {p.stem: ir.load(p) for p in EXAMPLES}
    return {name: (prog, D.TargetInfo.of(prog, CFG)) for name, prog in programs.items()}


@pytest.fixture(scope="module")
def overfit(seven):
    torch.manual_seed(0)
    model = BrainV1(CFG, d=64, layers=2, heads=4)
    batch = collate(program_samples(seven["crate"][0], CFG)[0])
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(150):
        opt.zero_grad()
        model.loss(*batch)["total"].backward()
        opt.step()
    return model.eval()


def test_width_one_is_greedy_on_seven(seven, overfit):
    torch.manual_seed(2)
    random = BrainV1(CFG, d=32, layers=1, heads=4).eval()
    failures = 0
    for model in (overfit, random):
        for name, (_, tgt) in seven.items():
            limit = 600 if model is overfit and name == "crate" else 60
            got, tokens, why = D.greedy(model, tgt, CFG, max_tokens=limit)
            result = D.beam(model, tgt, CFG, B=1, K=1, max_tokens=limit)
            assert result.reason == why, name
            if got is None:
                assert not result.finished and result.tokens == tokens and result.dead == {why: 1}, name
                failures += model is random
            else:
                assert len(result.finished) == 1 and result.finished[0][1:] == (tokens, got), name
            if limit == 600:
                assert got is not None and tokens[-1]["t"] == "END"
    assert failures


def test_scalar_and_reference_beams_are_identical(seven, overfit):
    count = 0
    for name, (_, tgt) in seven.items():
        a, b = [D.beam(overfit, tgt, CFG, B=2, K=3, max_tokens=60, native=arm) for arm in ("scalar", None)]
        assert a == b, name  # includes exact logps, tokens, programs, dead counts, diagnostics
        for (_, _, p), (_, _, q) in zip(a.finished, b.finished):
            left, right = build(p, CFG), build(q, CFG)
            assert len(left) == len(right) > 0
            for x, y in zip(left, right):
                assert x.mesh.verts.tobytes() == y.mesh.verts.tobytes()
                assert x.mesh.faces == y.mesh.faces and x.mesh.seams == y.mesh.seams
                assert x.frame.tobytes() == y.frame.tobytes()
            count += 1
    assert count


def _same_inputs(a, b):
    assert a.keys() == b.keys()
    for key, x in a.items():
        y = b[key]
        if isinstance(x, np.ndarray):
            assert x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes(), key
        else:
            assert x == y, key


def test_scalar_and_reference_at_every_expert_prefix(seven):
    bc = BuildCache(CFG, prefix=True, native="scalar")
    widths = blocked = 0
    fields = T["tokens"]["OP"]["fields"]
    for prog, tgt in seven.values():
        _, tokens = program_samples(prog, CFG)
        cache, ref_cache = {}, {}
        for i in range(1, len(tokens)):
            prefix = tokens[:i]
            a = D.prefix_inputs(prefix, tgt, CFG, T, cache, bc)
            b = D.prefix_inputs(prefix, tgt, CFG, T, ref_cache, None)
            _same_inputs(a, b)
            if not a["local_ops"]:
                continue
            scalar = D.mask_fn_for(prefix, a, CFG, T, T["parts_max"], bc)
            ref = D.mask_fn_for(prefix, b, CFG, T, T["parts_max"])
            # Check every selector, including empty selections and non-expert variants.
            for kind in ("inset", "extrude", "bevel"):
                sel = "edges" if kind == "bevel" else "faces"
                key = "inset" if kind == "extrude" else "width"
                for j, _ in enumerate(F.classes(T, fields[sel])):
                    rows = [("kind", F.classes(T, fields["kind"]).index(kind), None), (sel, j, None)]
                    x, y = scalar("OP", key, rows), ref("OP", key, rows)
                    assert x.dtype == y.dtype == bool and x.tobytes() == y.tobytes()
                    widths += bool(x.any())
                    blocked += not x.any()
    assert widths > 0 and blocked > 0 and bc.native.counts["native_ops"] > 0 and bc.prefix.replayed > 0


class Script:
    """One list of (flattened rows, logp) per expansion. Unexpected calls fail immediately."""
    pmax = T["parts_max"]

    def __init__(self, *calls):
        self.calls = list(calls)

    def topk_tokens(self, batch, mask_fn, k, trunk=None):
        assert batch["parts"].shape[0] == 1
        return self.calls.pop(0)[:k], None


@pytest.fixture(scope="module")
def example(seven):
    prog, tgt = seven["crate"]
    samples, tokens = program_samples(prog, CFG)

    def rows(typ):
        return next(s["y"] for s in samples if tokens[s["i"]]["t"] == typ)

    return tgt, rows("PART"), rows("PRIM"), rows("POSE"), rows("END")


def _change(rows, key, value):
    return [(f, value if f == key else k, r) for f, k, r in rows]


def test_lineage_cache_matches_fresh_prefix(monkeypatch, example):
    tgt, part, prim, pose, end = example
    poses = [(_change(pose, "translate[0].coarse", i), -1.) for i in range(20, 24)]
    model = Script([(part, 0.)], [(prim, 0.)], poses, *([[(end, 0.)]] * 4))
    original = D.prefix_inputs
    committed = set()

    def checked(tokens, tgt, cfg, t, cache, bc):
        s = original(tokens, tgt, cfg, t, cache, bc)
        _same_inputs(s, original(tokens, tgt, cfg, t, {}))
        if len(s["parts"]) == 1:
            committed.add(s["parts"].tobytes())
        return s

    monkeypatch.setattr(D, "prefix_inputs", checked)
    r = D.beam(model, tgt, CFG, B=4, K=4)
    assert len(committed) == len(r.finished) == r.stats["max_live"] == 4
    fine = T["quant"]["translate"]["fine"]
    assert [toks[-2]["translate"][0][0] // fine for _, toks, _ in r.finished] == list(range(20, 24))


def test_order_ties_end_slots_and_exact_stop(example):
    tgt, part, prim, pose, end = example
    other = _change(pose, "translate[0].coarse", 5)
    # Two finishes at -4. Both PARTs must still be admitted. The better live -2 drops to -3
    # one step before it wins. At depth 8 both live prefixes tie the worst retained finish.
    model = Script([(part, 0.)], [(prim, 0.)], [(pose, -1.), (other, -2.)],
                   [(part, -1.), (end, -3.)], [(end, -2.), (part, -2.)],
                   [(prim, 0.)], [(prim, 0.)], [(pose, -1.)], [(other, 0.)],
                   [(end, -0.25), (part, -1.)], [(part, 0.)])
    r = D.beam(model, tgt, CFG, B=2, K=2)
    assert not model.calls and not r.dead
    assert r.stats["steps"] == 7 and r.stats["expansions"] == 11
    assert [(lp, len(tokens)) for lp, tokens, _ in r.finished] == [(-3.25, 8), (-4., 5)]
    assert r.finished[1][1][3] == r.finished[0][1][3]  # parent rank breaks the tie


def test_only_one_finish_cannot_stop_a_width_two_beam(example):
    tgt, part, prim, pose, end = example
    model = Script([(part, 0.)], [(prim, 0.)], [(pose, 0.)], [(end, -1.), (part, -2.)],
                   [(prim, 0.)], [(pose, 0.)], [(end, -1.)])
    r = D.beam(model, tgt, CFG, B=2, K=2)
    assert [lp for lp, _, _ in r.finished] == [-1., -3.]


def test_dead_child_and_duplicate_do_not_use_slots(monkeypatch, example):
    tgt, part, prim, pose, end = example
    bad = _change(part, "colour", 1)
    original = D.prefix_inputs

    def checked(tokens, *args):
        if tokens[-1].get("colour") == 1:
            raise IRError("parts[2] invalid; details")
        return original(tokens, *args)

    monkeypatch.setattr(D, "prefix_inputs", checked)
    model = Script([(bad, -1.), (bad, -2.), (part, -3.)], [(prim, 0.)], [(pose, 0.)], [(end, 0.)])
    r = D.beam(model, tgt, CFG, B=1, K=3, max_tokens=5)
    assert r.finished and r.finished[0][0] == -3. and r.reason is None
    assert r.dead == {"ir:parts invalid": 1}
    assert r.stats == dict(steps=4, expansions=4, children_tried=6, deduped=1, max_live=1)


def test_kernel_error_measuring_width_only_kills_its_prefix(example):
    tgt, part, prim, pose, end = example
    angle = F.classes(T, T["tokens"]["ARRAY"]["fields"]["angle"]).index(360.0)
    array = [("token", F.TYPES.index("ARRAY"), None), ("mode", 1, None), ("count", 2, None),
             ("axis", 2, None), ("angle", angle, None)]

    class TryWidth(Script):
        def topk_tokens(self, batch, mask_fn, k, trunk=None):
            if batch["open_feat"][0, 49]:  # the open part could not build
                kind = F.classes(T, T["tokens"]["OP"]["fields"]["kind"]).index("inset")
                mask_fn("OP", "width", [("kind", kind, None), ("faces", 0, None)])
            return super().topk_tokens(batch, mask_fn, k)

    # Four radial copies of a centred square box coincide. Its POSE sibling can still finish.
    model = TryWidth([(part, 0.)], [(prim, 0.)], [(array, -1.), (pose, -2.)], [(end, 0.)])
    r = D.beam(model, tgt, CFG, B=2, K=2)
    assert r.dead == {"kernel:open.ops: coincident_faces": 1}
    assert [lp for lp, _, _ in r.finished] == [-2.]
    assert r.stats["expansions"] == 5


def test_all_dead_and_max_tokens(monkeypatch, example):
    tgt, part, _, _, end = example
    original = D.prefix_inputs

    def checked(tokens, *args):
        if len(tokens) == 2:
            if tokens[-1]["colour"] == 1:
                raise IRError("bad part")
            raise KernelError("bad_mesh")
        return original(tokens, *args)

    monkeypatch.setattr(D, "prefix_inputs", checked)
    for limit in (1, 2):
        r = D.beam(Script([(part, 0.)]), tgt, CFG, B=1, K=1, max_tokens=limit)
        assert len(r.tokens) == limit and r.dead == {"max_tokens": 1} and r.reason == "max_tokens"
    r = D.beam(Script([(part, -1.), (_change(part, "colour", 1), -2.)]), tgt, CFG, B=2)
    assert not r.finished and r.tokens[-1]["colour"] == 0
    assert r.reason == "kernel:None.ops[None]: bad_mesh" and r.dead == {r.reason: 1, "ir:bad part": 1}
    r = D.beam(Script([]), tgt, CFG)
    assert r.tokens == [tgt.begin] and r.dead == {"mask:no_legal_token": 1}
    monkeypatch.setattr(D, "prefix_inputs", original)
    r = D.beam(Script([(part, 0.)], [(end, 0.)]), tgt, CFG)
    assert r.reason == "decode:KeyError" and r.tokens[-1]["t"] == "END"  # missing PRIM size


def test_eval_verifies_all_and_picks_best_iou(monkeypatch, seven):
    prog, tgt = seven["crate"]
    candidates = [SimpleNamespace(parts=[None] * i) for i in range(1, 6)]
    result = D.BeamResult([(-i, [None] * (i + 5), p) for i, p in enumerate(candidates)], {}, [], None, {})
    monkeypatch.setattr(E, "beam", lambda *args, **kwargs: result)
    builds, scored = [], []
    target = object()

    def reference(p, cfg):
        builds.append(p)
        if p is candidates[1]:
            raise KernelError("bad_mesh")
        return p

    def verify(mesh, p, ref, cfg, gates):
        assert mesh is p and ref is target and gates == "fast"
        i = candidates.index(p)
        scored.append(i)
        return {"iou_orbit": [0.31, None, 0.99, 0.7, 0.7][i],
                "failures": [SimpleNamespace(code="gate")] if i == 2 else []}

    monkeypatch.setattr(E, "build", reference)
    monkeypatch.setattr(E, "Target", lambda *args: target)
    monkeypatch.setattr(E, "score", verify)
    row = E.beam_score(None, "crate", prog, CFG, B=5, K=6)
    assert builds == [prog] + candidates
    assert scored == [0, 2, 3, 4]
    assert row["iou"] == 0.7 and row["iou_rank0"] == 0.31 and row["best_rank"] == 3
    assert row["parts"] == 4 and row["tokens"] == 8 and row["n_finished"] == 5
    assert row["gate"] == [] and row["error"] is None and row["decoder"] == "beam"
    result.finished.clear()
    result.tokens, result.reason = [tgt.begin], "mask:no_legal_token"
    result.dead[result.reason] = 1
    row = E.beam_score(None, "crate", prog, CFG)
    assert row["iou"] == 0 and row["tokens"] == 1 and row["error"] == result.reason
    assert row["best_rank"] is None and row["n_finished"] == 0 and row["dead"] == result.dead


def test_rule_b_caps_greedy_width_and_deduplicates_beam_siblings(monkeypatch, example):
    from polyzero.model import fields as F, width_mask as W

    tgt, part, prim, pose, end = example
    c, d, cap = F.codec_options(T), tgt.begin["D"], 0.1
    k = next(k for k, legal in enumerate(W.legal_bins(d, cap, c)) if legal and W.top4(d, k, c) > cap)
    klass = F.classes(T, T["tokens"]["OP"]["fields"]["kind"]).index("inset")
    faces = F.classes(T, T["tokens"]["OP"]["fields"]["faces"]).index("top")

    def inset(r):
        return [("token", F.TYPES.index("OP"), None), ("kind", klass, None), ("faces", faces, None),
                ("width", k, r)]

    monkeypatch.setattr(D, "op_wmax", lambda *args: (cap, {}))
    greedy = Script([(part, 0.)], [(prim, 0.)], [(inset(0.9), -1.)], [(pose, 0.)], [(end, 0.)])
    program, tokens, error = D.greedy(greedy, tgt, CFG, max_tokens=6)
    assert error is None
    assert tokens[3]["width"]["bin"] == (k, W.max_residual(d, k, cap, c))
    assert program.parts[0].ops[1].params["width"] == cap
    model = Script([(part, 0.)], [(prim, 0.)], [(inset(0.9), -2.), (inset(0.8), -1.)],
                   [(pose, 0.)], [(end, 0.)])
    result = D.beam(model, tgt, CFG, B=2, K=2, max_tokens=6, native=None)
    assert result.stats["deduped"] == 1
    assert [(lp, ts) for lp, ts, _ in result.finished] == [(-1., tokens)]


def test_rule_b_masks_unavailable_selectors_and_keeps_extrude_without_inset(monkeypatch, seven):
    prog, tgt = seven["crate"]
    _, tokens = program_samples(prog, CFG)
    prefix = tokens[:3]
    state = D.prefix_inputs(prefix, tgt, CFG)
    fields = T["tokens"]["OP"]["fields"]
    kinds = F.classes(T, fields["kind"])
    faces = F.classes(T, fields["faces"])
    monkeypatch.setattr(D, "op_wmax", lambda mesh, kind, selector, *args:
                        (0.1, {}) if kind == "bevel" and selector == "all" else (None, {"empty": 1}))
    mask = D.mask_fn_for(prefix, state, CFG, T, T["parts_max"])
    assert mask("OP", "kind", []).tolist() == [True, True, False, True, True]
    assert mask("OP", "edges", [("kind", kinds.index("bevel"), None)]).tolist() == [
        edge == "all" for edge in F.classes(T, fields["edges"])]
    rows = [("kind", kinds.index("extrude"), None), ("faces", faces.index("all"), None)]
    assert mask("OP", "inset.present", rows).tolist() == [True, False]
