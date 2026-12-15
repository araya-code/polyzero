"""Value-guided token beam tests (task beam_value)."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from polyzero import ir
from polyzero.config import load_config
from polyzero.kernel import build
from polyzero.model import decode_v1 as D
from polyzero.model import fields as F
from polyzero.model import value_data as VD
from polyzero.model.brain_v1 import BrainV1, load_weights, make
from polyzero.model.part_features import N_IN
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
    for p in model.leaf.parameters():
        p.data.add_(0.05 * torch.randn_like(p))
    model.value_q.data.add_(0.05 * torch.randn_like(model.value_q))
    return model.eval()


@pytest.fixture(scope="module")
def example(seven):
    prog, tgt = seven["crate"]
    samples, tokens = program_samples(prog, CFG)

    def rows(typ):
        return next(s["y"] for s in samples if tokens[s["i"]]["t"] == typ)

    return tgt, rows("PART"), rows("PRIM"), rows("POSE"), rows("END")


def _change(rows, key, value):
    return [(f, value if f == key else k, r) for f, k, r in rows]


TRUNK = (None, None, torch.zeros(1, 1, 4), None)  # scripted models: value_shared ignores the memory


class ValueScript:
    """Scripted model with per-expansion [(rows, logp, V)] entries."""
    pmax = T["parts_max"]
    d = 4

    def __init__(self, *calls):
        self.calls = list(calls)
        self._pending_values = []

    def open_step(self, state, rows):
        return torch.zeros(self.d)

    def topk_tokens(self, batch, mask_fn, k, trunk=None):
        assert batch["parts"].shape[0] == 1
        items = self.calls.pop(0)[:k]
        self._pending_values = [float(v) for _, _, v in items]
        return [(rows, lp) for rows, lp, _ in items], TRUNK

    def value_shared(self, h, pad, children):
        vals = torch.tensor(self._pending_values, dtype=torch.float32)
        assert children["open_feat"].shape[0] == len(vals)
        self._pending_values = []
        return vals


def test_value_weight_zero_matches_frozen_stub_and_real_model(monkeypatch, seven, overfit, example):
    tgt, part, prim, pose, end = example
    other = _change(pose, "translate[0].coarse", 5)

    class PolicyOnlyStub:
        pmax = T["parts_max"]

        def __init__(self):
            self.calls = [
                [(part, 0.)], [(prim, 0.)], [(pose, -1.), (other, -2.)],
                [(part, -1.), (end, -3.)], [(end, -2.), (part, -2.)],
                [(prim, 0.)], [(prim, 0.)], [(pose, -1.)], [(other, 0.)],
                [(end, -0.25), (part, -1.)], [(part, 0.)],
            ]

        def topk_tokens(self, batch, mask_fn, k, trunk=None):
            return self.calls.pop(0)[:k], None

    built_tokens = []
    orig_prefix = D.prefix_inputs

    def count_prefix(tokens, *args):
        built_tokens.append(tokens)
        return orig_prefix(tokens, *args)

    monkeypatch.setattr(D, "prefix_inputs", count_prefix)
    stub = PolicyOnlyStub()
    r = D.beam(stub, tgt, CFG, B=2, K=2, value_weight=0.0)
    assert not stub.calls and not r.dead
    assert r.stats == dict(steps=7, expansions=11, children_tried=15, deduped=0, max_live=2)
    assert [(lp, len(toks)) for lp, toks, _ in r.finished] == [(-3.25, 8), (-4., 5)]
    assert all(len(t) == 3 for t in r.finished)
    assert len(built_tokens) == 13

    monkeypatch.setattr(D, "prefix_inputs", orig_prefix)
    monkeypatch.setattr(overfit, "value_shared", lambda *a, **kw: pytest.fail("value_shared called at vw=0"))
    monkeypatch.setattr(overfit, "open_step", lambda *a, **kw: pytest.fail("open_step called at vw=0"))
    for name in ("crate", "barrel"):
        _, t_info = seven[name]
        a = D.beam(overfit, t_info, CFG, B=2, K=3, max_tokens=60)
        b = D.beam(overfit, t_info, CFG, B=2, K=3, max_tokens=60, value_weight=0.0)
        assert a == b
        assert all(len(item) == 3 for item in b.finished)
        assert "leaves_valued" not in b.stats and "seconds" not in b.stats


def test_shared_value_matches_plain_value(seven):
    torch.manual_seed(0)
    for preset_model in (make("nano5", CFG).eval(), BrainV1(CFG, d=64, layers=2, heads=4).eval()):
        for p in preset_model.parameters():
            p.data.add_(0.05 * torch.randn_like(p))
        prog, tgt = seven["crate"]
        samples, tokens = program_samples(prog, CFG)
        parent = samples[2]  # open part before OP/POSE; includes part padding + palette padding
        b, _, _ = collate([parent])
        with torch.inference_mode():
            _, _, h, pad = preset_model(b)
            kids = []
            for tok in (tokens[3], tokens[4], {"t": "END"}):
                c = VD.child_inputs(tokens, 3, tok, tgt, CFG)
                kids.append(c)
            k = len(kids)
            child = {
                "open_feat": torch.as_tensor(np.stack([x["open"] for x in kids]), dtype=torch.float32),
                "open_state": torch.stack([preset_model.open_state_of(x["open_rows"]) for x in kids]),
                "state": torch.as_tensor(np.stack([x["state"] for x in kids])),
                "target": b["target"],
                "palette": b["palette"],
            }
            got = preset_model.value_shared(h, pad, child)
            child_expanded = {**child, "target": b["target"].expand(k, -1, -1, -1),
                              "palette": b["palette"].expand(k, -1, -1)}
            ref = preset_model.value(h.expand(k, -1, -1), pad.expand(k, -1), child_expanded)
        assert got.shape == ref.shape == (k,)
        assert (got - ref).abs().max().item() < 1e-5
        assert torch.equal(got.argsort(), ref.argsort())


def test_incremental_gru_matches_full_recompute(seven, overfit):
    with torch.no_grad():
        for name, (prog, _) in seven.items():
            samples, tokens = program_samples(prog, CFG)
            all_rows = {}
            for i, f, k, r in F.flatten(tokens, CFG):
                all_rows.setdefault(i, []).append((f, k, r))
            state = overfit.open_state_of([])
            for s in samples:
                tok_rows = all_rows[s["i"]]
                child_open = s["open_rows"] + [tok_rows] if tokens[s["i"]]["t"] not in ("PART", "POSE", "END") else (
                    [tok_rows] if tokens[s["i"]]["t"] == "PART" else []
                )
                state = overfit.open_step(state, tok_rows)
                ref = overfit.open_state_of(child_open)
                assert torch.allclose(state, ref, atol=0, rtol=0), (name, s["i"])

    # Also verify incremental open_state inside a real beam(value_weight=1.0) call.
    seen_open_states = []
    orig_vs = overfit.value_shared

    def check_vs(h, pad, children):
        seen_open_states.append(children["open_state"].clone())
        return orig_vs(h, pad, children)

    _, tgt = seven["crate"]
    orig_os = overfit.open_state_of
    expected_from_prefixes = []
    orig_prefix = D.prefix_inputs

    def track_prefix(tokens, *args):
        out = orig_prefix(tokens, *args)
        if len(tokens) > 1:
            expected_from_prefixes.append(orig_os(out["open_rows"]))
        return out

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(overfit, "value_shared", check_vs)
        mp.setattr(D, "prefix_inputs", track_prefix)
        res = D.beam(overfit, tgt, CFG, B=2, K=2, max_tokens=20, value_weight=1.0)
    assert res.stats["value_calls"] > 0
    assert seen_open_states
    flat_seen = torch.cat(seen_open_states, 0)
    assert flat_seen.shape[0] >= len(expected_from_prefixes) > 0
    # Every non-END prefix state built in prefix_inputs appears identically in open_state passed to value_shared.
    for exp in expected_from_prefixes:
        assert any(torch.equal(exp, got) for got in flat_seen)


def test_stub_value_inverts_logp_order_and_clips(example):
    tgt, part, prim, pose, end = example
    pose_b = _change(pose, "translate[0].coarse", 5)
    # Child A has higher logp (-0.5) and V=-3.0 (clipped to 0.0 -> score -0.5).
    # Child B has lower logp (-1.0) and V=5.0 (clipped to 1.0 -> score -1.0 + 2.0 = +1.0).
    # With B=1, value_weight=2.0 must pick B over A.
    model = ValueScript(
        [(part, 0.0, 0.5)],
        [(prim, 0.0, 0.5)],
        [(pose, -0.5, -3.0), (pose_b, -1.0, 5.0)],
        [(end, 0.0, 1.5)],
    )
    r = D.beam(model, tgt, CFG, B=1, K=2, value_weight=2.0)
    assert not model.calls
    assert len(r.finished) == 1
    score, logp, v, toks, prog = r.finished[0]
    assert score == pytest.approx(1.0) and logp == pytest.approx(-1.0) and v == 1.0
    assert toks[-2]["translate"][0][0] // T["quant"]["translate"]["fine"] == 5
    assert prog is not None
    assert r.stats["value_calls"] == 4 and r.stats["leaves_valued"] == 5

    # When score ties, parent rank then child rank breaks the tie; finished is ordered by score.
    model2 = ValueScript(
        [(part, 0.0, 0.0)],
        [(prim, 0.0, 0.0)],
        [(pose, -1.0, 1.0), (pose_b, -1.5, 1.0)],  # parent 0: logp -1.0; parent 1: logp -1.5
        [(end, -1.0, 0.5)],                        # parent 0 finish: logp -2.0, V=0.5, score -1.5
        [(end, -0.5, 0.5)],                        # parent 1 finish: logp -2.0, V=0.5, score -1.5 (tie -> parent 0 first)
    )
    r2 = D.beam(model2, tgt, CFG, B=2, K=2, value_weight=1.0)
    assert [(s, lp, v_) for s, lp, v_, _, _ in r2.finished] == [(-1.5, -2.0, 0.5), (-1.5, -2.0, 0.5)]
    assert r2.finished[0][3][3] != r2.finished[1][3][3]
    assert r2.finished[0][3][3]["translate"][0][0] == F.unflatten([(0, f, k, r) for f, k, r in pose],
                                                                    tgt.begin["D"], CFG)[0]["translate"][0][0]


def test_non_finite_value_is_an_error(example):
    tgt, part, *_ = example
    with pytest.raises(FloatingPointError, match="non-finite"):
        D.beam(ValueScript([(part, 0.0, float("nan"))]), tgt, CFG, B=1, K=1, value_weight=1.0)


def test_bound_stops_neither_early_nor_late(example):
    tgt, part, prim, pose, end = example
    pose_b = _change(pose, "translate[0].coarse", 5)
    # Step 1..2: 1 beam -> PART -> PRIM
    # Step 3: two POSE branches (pose -2.0 V=1.0 -> score 0.0; pose_b -2.0 V=1.0 -> score 0.0)
    # Step 4:
    #   - parent 0 produces END (-2.5, V=0.75 -> score -1.0) and PART (-3.5, V=1.0 -> score -1.5)
    #   - parent 1 produces END (-2.5, V=0.75 -> score -1.0) and PART (-2.5, V=0.0 -> score -2.5)
    # After step 4: finished has 2 completions with worst score -1.0.
    # Live beams:
    #   live[0] = (logp -3.5, score -1.5) -> bound -3.5 + 2.0 = -1.5 <= -1.0
    #   live[1] = (logp -2.5, score -2.5) -> parent logp ONLY is -2.5 <= -1.0 (would stop early!),
    #                                         but true bound -2.5 + 2.0 = -0.5 > -1.0 (must continue!).
    # Steps 5..6: live[0] and live[1] advance through PRIM -> POSE (max bound still -0.5 > -1.0).
    # Step 7:
    #   live[0] expands PART (-1.0, V=1.0 -> bound -3.5 <= -1.0)
    #   live[1] expands END (0.0, V=1.0 -> score -0.5 > -1.0!) and PART (-0.5, V=1.0 -> bound -3.0 + 2.0 = -1.0)
    # After step 7: finished has [(-0.5, ...), (-1.0, ...)] (worst -1.0), and max live bound is -3.0 + 2.0 = -1.0 <= -1.0!
    # Must stop immediately after step 7 without expanding step 8!
    model = ValueScript(
        [(part, 0.0, 0.0)],
        [(prim, 0.0, 0.0)],
        [(pose, -2.0, 1.0), (pose_b, -2.0, 1.0)],
        [(end, -0.5, 0.75), (part, -1.5, 1.0)],
        [(end, -0.5, 0.75), (part, -0.5, 0.0)],
        [(prim, -1.0, 1.0)],
        [(prim, 0.0, 0.0)],
        [(pose, 0.0, 1.0)],
        [(pose, 0.0, 0.0)],
        [(part, -1.0, 1.0)],
        [(end, 0.0, 1.0), (part, -0.5, 1.0)],
    )
    r = D.beam(model, tgt, CFG, B=2, K=2, value_weight=2.0)
    assert not model.calls
    assert r.stats["steps"] == 7 and r.stats["expansions"] == 11
    assert [(s, lp, v) for s, lp, v, _, _ in r.finished] == [(-0.5, -2.5, 1.0), (-1.0, -2.5, 0.75)]


def test_scalar_and_reference_identical_with_value(seven, overfit):
    count = 0
    for name, (_, tgt) in seven.items():
        limit = 80 if name == "crate" else 40
        a, b = [D.beam(overfit, tgt, CFG, B=2, K=3, max_tokens=limit, native=arm, value_weight=1.0)
                for arm in ("scalar", None)]
        assert a == b, name
        assert a.stats["value_calls"] > 0 and a.stats["leaves_valued"] > 0
        for item_a, item_b in zip(a.finished, b.finished):
            score_a, lp_a, v_a, toks_a, p_a = item_a
            score_b, lp_b, v_b, toks_b, p_b = item_b
            assert score_a == score_b and lp_a == lp_b and v_a == v_b and toks_a == toks_b
            assert 0.0 <= v_a <= 1.0 and score_a == lp_a + v_a
            left, right = build(p_a, CFG), build(p_b, CFG)
            assert len(left) == len(right) > 0
            for x, y in zip(left, right):
                assert x.mesh.verts.tobytes() == y.mesh.verts.tobytes()
                assert x.mesh.faces == y.mesh.faces and x.mesh.seams == y.mesh.seams
                assert x.frame.tobytes() == y.frame.tobytes()
            count += 1
    assert count


def test_end_child_inputs_and_no_double_build(monkeypatch, seven, overfit):
    prog, tgt = seven["crate"]
    orig_prefix = D.prefix_inputs
    orig_forward = overfit.forward
    orig_vs = overfit.value_shared
    built_keys = []
    trunk_calls = [0]

    def tracked_prefix(tokens, tgt_, cfg, t, cache, bc=None):
        assert tokens[-1]["t"] != "END", "END child must not call prefix_inputs"
        built_keys.append(json.dumps(tokens, sort_keys=True))
        return orig_prefix(tokens, tgt_, cfg, t, cache, bc)

    def tracked_forward(b):
        trunk_calls[0] += 1
        return orig_forward(b)

    # Also test exact END child inputs against value_data.child_inputs in a deterministic setup.
    _, tokens = program_samples(prog, CFG)
    pose_idx = next(i for i, x in enumerate(tokens) if x["t"] == "POSE") + 1
    ref_end = VD.child_inputs(tokens, pose_idx, {"t": "END"}, tgt, CFG)

    def checked_vs(h, pad, children):
        for j in range(children["open_feat"].shape[0]):
            if not children["open_feat"][j].any() and not children["open_state"][j].any():
                # Could be POSE or END; verify at least against ref_end when state matches
                if np.array_equal(children["state"][j].numpy(), ref_end["state"]):
                    assert np.array_equal(children["open_feat"][j].numpy(), ref_end["open"].astype(np.float32))
                    assert torch.equal(children["open_state"][j], overfit.open_state_of([]))
        return orig_vs(h, pad, children)

    monkeypatch.setattr(D, "prefix_inputs", tracked_prefix)
    monkeypatch.setattr(overfit, "forward", tracked_forward)
    monkeypatch.setattr(overfit, "value_shared", checked_vs)
    res = D.beam(overfit, tgt, CFG, B=4, K=4, max_tokens=60, value_weight=1.0)
    assert res.finished
    assert len(built_keys) == len(set(built_keys)), "a child was built more than once"
    assert trunk_calls[0] == res.stats["expansions"]
    assert res.stats["value_calls"] <= res.stats["expansions"]
    # Explicit deterministic check on END child after expert POSE prefix.
    end_rows = [("token", F.TYPES.index("END"), None)]
    parent_open = torch.zeros(overfit.d)
    samples_c, _ = program_samples(prog, CFG)
    pose_pos = next(i for i, x in enumerate(tokens) if x["t"] == "POSE")
    assert pose_idx == pose_pos + 1 and tokens[pose_idx - 1]["t"] == "POSE"
    end_calls = []

    class EndOnlyStub:
        pmax = overfit.pmax
        d = overfit.d

        def __init__(self):
            self._step = 0
            self._seq = [samples_c[j]["y"] for j in range(pose_pos)]
            self._in_end = False

        def open_step(self, state, rows):
            return overfit.open_step(state, rows)

        def topk_tokens(self, batch, mask_fn, k, trunk=None):
            if self._step < len(self._seq):
                tok = self._seq[self._step]
                self._step += 1
                return [(tok, 0.0)], TRUNK
            self._in_end = True
            return [(end_rows, 0.0)], TRUNK

        def value_shared(self, h, pad, children):
            if self._in_end:
                end_calls.append({
                    "open_feat": children["open_feat"][0].numpy().copy(),
                    "open_state": children["open_state"][0].clone(),
                    "state": children["state"][0].numpy().copy(),
                })
            return torch.zeros(children["open_feat"].shape[0])

    r_end = D.beam(EndOnlyStub(), tgt, CFG, B=1, K=1, value_weight=1.0)
    assert r_end.finished and len(end_calls) == 1
    assert np.array_equal(end_calls[0]["open_feat"], ref_end["open"].astype(np.float32))
    assert torch.equal(end_calls[0]["open_state"], parent_open)
    assert np.array_equal(end_calls[0]["state"], ref_end["state"])
    assert not any(json.loads(k)[-1]["t"] == "END" for k in built_keys)


def test_missing_value_weights_timing_and_eval_row(tmp_path, monkeypatch, seven):
    torch.manual_seed(0)
    model = BrainV1(CFG, d=32, layers=1, heads=4).eval()
    stripped = {k: v for k, v in model.state_dict().items() if not (k.startswith("leaf.") or k == "value_q")}
    missing = load_weights(model, stripped)
    assert missing
    prog, tgt = seven["crate"]
    assert D.beam(model, tgt, CFG, B=1, K=1, max_tokens=5, value_weight=0.0).stats["steps"] >= 1
    with pytest.raises(ValueError, match="value weights"):
        D.beam(model, tgt, CFG, B=1, K=1, max_tokens=5, value_weight=1.0)

    # eval_step7 refuses --value-weight > 0 on a policy-only checkpoint.
    ckpt = tmp_path / "policy_only.pt"
    torch.save({"model": stripped, "preset": "tiny32", "step": 1}, ckpt)
    monkeypatch.setattr(E, "make", lambda preset, cfg, table=None: BrainV1(cfg, d=32, layers=1, heads=4))
    monkeypatch.setattr("sys.argv", [
        "eval_step7.py", "--ckpt", str(ckpt), "--set", "seven",
        "--decoder", "beam", "--value-weight", "1.0", "--out", str(tmp_path / "out.jsonl"),
    ])
    with pytest.raises(SystemExit, match="value weights"):
        E.main()

    # Full weights restore value_weight > 0 and timing=True splits seconds.
    full = BrainV1(CFG, d=32, layers=1, heads=4).eval()
    assert load_weights(model, full.state_dict()) == []
    r_timed = D.beam(model, tgt, CFG, B=2, K=2, max_tokens=6, value_weight=1.0, timing=True)
    assert set(r_timed.stats["seconds"]) == {"trunk", "build", "value", "mask"}
    assert all(v >= 0.0 for v in r_timed.stats["seconds"].values())
    assert r_timed.stats["seconds"]["value"] > 0.0
    r0_timed = D.beam(model, tgt, CFG, B=2, K=2, max_tokens=6, value_weight=0.0, timing=True)
    assert r0_timed.stats["seconds"]["value"] == 0.0

    # eval_step7 handles 5-tuple finished and records value_weight in beam rows.
    cand = SimpleNamespace(parts=[None, None])
    fake_res = D.BeamResult([(0.5, -0.5, 1.0, [None] * 6, cand)], {}, [], None, {"leaves_valued": 3})
    monkeypatch.setattr(E, "beam", lambda *a, **kw: fake_res)
    monkeypatch.setattr(E, "build", lambda p, cfg: p)
    monkeypatch.setattr(E, "Target", lambda *a: object())
    monkeypatch.setattr(E, "score", lambda *a, **kw: {"iou_orbit": 0.85, "failures": []})
    row = E.beam_score(None, "crate", prog, CFG, B=2, K=2, value_weight=1.0)
    assert row["value_weight"] == 1.0 and row["iou"] == 0.85 and row["parts"] == 2 and row["tokens"] == 6
