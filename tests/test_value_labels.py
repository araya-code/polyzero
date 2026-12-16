"""Value labels keep showable children, enforce search legality and run the R5 checks."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from polyzero.config import load_config
from polyzero.ir.schema import Op, Part, Program
from polyzero.model import actions as A, fields as F
from scripts import canary_check, value_labels as V

CFG = load_config()
C = F.codec_options(F.table())


def _box():
    return Part("box", [Op("prim", {"type": "box", "size": [1., 1., 1.]})], None, 0, 0, "none")


def _program(part):
    return Program("box", 1, ["#908070"], "tiny", [part])


class Draw:
    def __init__(self, *tokens):
        self.tokens = list(tokens)

    def token(self, typ, rng, parts, palette):
        if self.tokens and typ == self.tokens[0]["t"]:
            return self.tokens.pop(0)
        return None


def test_keeps_showable_child_when_expert_suffix_fails(monkeypatch):
    box = _box()
    box.ops.extend([Op("loopcut", {"axis": "z", "position": 0.5}),
                    Op("extrude", {"faces": "top", "mode": "individual", "distance": 0.1, "inset": 0.0})])
    prog = _program(box)
    tokens = A.encode(prog, CFG)
    j = next(i for i, tok in enumerate(tokens) if tok.get("kind") == "loopcut")
    child = dict(tokens[j], axis="x")
    encode = A.encode

    def fails_on_suffix(program, *args, **kwargs):
        ops = program.parts[0].ops
        if len(ops) > 2 and ops[1].kind == "loopcut" and ops[1].params["axis"] == "x":
            raise ValueError("changed prefix invalidates the full program")
        return encode(program, *args, **kwargs)

    monkeypatch.setattr(A, "encode", fails_on_suffix)
    rows = V.label_program("suffix-error", prog, CFG, Draw(child), C)
    row = next(r for r in rows if r["t"] == j and r["kind"] == "same")
    expert = A.encode(prog, CFG, c=C)
    assert row["label"] == 0 and row["error"] == "ValueError"
    assert row["sibling"] == dict(expert[j], axis="x")


def test_keeps_open_pre_and_rejects_pose_before_the_mirror():
    box = _box()
    box.ops.extend([Op("xform", {"translate": [0.25, 0., 0.]}), Op("mirror", {"axis": "x"})])
    prog = _program(box)
    tokens = A.encode(prog, CFG)
    j = next(i for i, tok in enumerate(tokens) if tok["t"] == "PRE")
    candidate = dict(tokens[j], translate=A.Q(tokens[0]["D"]).vlin([0., 0.15, 0.]))
    rows = V.label_program("pending-mirror", prog, CFG, Draw(candidate), C)
    row = next(r for r in rows if r["t"] == j and r["kind"] == "same")
    table = A.encode(prog, CFG, c=C)
    expected = dict(table[j], translate=A.Q(table[0]["D"], C).vlin([0., 0.15, 0.]))
    assert row["sibling"] == expected and row["label"] == 0 and row["error"] == "ValueError"
    early = next(r for r in rows if r["t"] == j + 1 and r["kind"] == "early_pose")
    assert early["sibling"] is None and early["error"] == "illegal"


def test_illegal_draws_are_replaced_within_the_same_position():
    prog = _program(_box())
    real = A.encode(prog, CFG)[1]
    draw = Draw(dict(real, colour=1), dict(real, colour=2), dict(real, mirror="x"), dict(real, mirror="y"))
    rows = [r for r in V.label_program("draw-again", prog, CFG, draw, C) if r["t"] == 1]
    assert [r["error"] for r in rows] == ["illegal", "illegal", None, None]
    assert [r["sibling"] and r["sibling"]["mirror"] for r in rows] == [None, None, "x", "y"]


def test_overwide_draw_is_not_a_label():
    box = _box()
    box.ops.append(Op("inset", {"faces": "top", "width": 0.1}))
    prog = _program(box)
    expert = A.encode(prog, CFG)
    op = next(tok for tok in expert if tok.get("kind") == "inset")
    wide = dict(op, width={"sign": 1, "bin": (31, 0.0)})
    row = next(r for r in V.label_program("overwide", prog, CFG, Draw(wide), C) if r["kind"] == "same")
    assert row["sibling"] is None and row["error"] == "illegal"


def test_legal_bin_with_a_residual_above_the_cap_is_illegal():
    import numpy as np
    from polyzero.model import width_mask as W
    box = _box()
    box.ops.append(Op("inset", {"faces": "top", "width": 0.1}))
    tokens = A.encode(_program(box), CFG, c=C)
    i = next(j for j, tok in enumerate(tokens) if tok.get("kind") == "inset")
    d, k = tokens[0]["D"], tokens[i]["width"]["bin"][0]
    lo, step = W.bottom4(d, k, C), W.grid(d, C)[1]
    cap = W.decode_width(d, k, 0.0, c=C) + 2e-5  # floor4 of a 4-dp float may fall one step lower
    assert lo <= cap < W.top4(d, k, C)

    def legal(r):
        sib = dict(tokens[i], width=dict(tokens[i]["width"], bin=(k, r)))
        mask = lambda typ, key, rows: np.ones(len(F.TYPES), bool) if typ is None else None  # noqa: E731
        return V._legal_sibling(tokens[:i], sib, CFG, F.table(), mask, lambda kind, sel: cap)

    assert legal(0.0) and not legal(step / 2)


def test_target_distances_reuse_only_identical_silhouettes():
    import torch
    from polyzero.judge.soft import Target

    target = Target.__new__(Target)
    target.res, target.dev = 3, torch.device("cpu")
    a = torch.eye(3, dtype=torch.bool)
    b = a.flip(0)
    sil = torch.stack([a, b, a, ~a, b])
    expected = target._distance(sil)
    calls = []

    def distance(masks):
        calls.append(len(masks))
        return target._distance(masks)

    assert torch.equal(V._target_distances(sil, distance), expected)
    assert calls == [3]


def test_mask_reuse_depends_on_field_and_prior_choices():
    calls = []

    def mask(typ, field, rows):
        calls.append((typ, field))
        return [bool(rows[0][1])]

    reuse = V._cached_mask(mask, [], {})
    a, b = [("parent", 0, None)], [("parent", 1, None)]
    assert reuse("PART", "mirror", a) == [False]
    assert reuse("PART", "mirror", b) == [True]
    assert reuse("PART", "mirror", a) == [False]
    assert reuse("PART", "colour", b) == [True]
    assert calls == [("PART", "mirror"), ("PART", "mirror"), ("PART", "colour")]


def test_mask_reuse_keeps_residuals_apart_and_falls_back_like_the_old_path(monkeypatch):
    from polyzero.model import legality as L

    reuse = V._cached_mask(lambda typ, field, rows: [rows[0][2] > 0], [], {})
    assert reuse("PRIM", "size", [("size", 3, .1)]) == [True]
    assert reuse("PRIM", "size", [("size", 3, -.1)]) == [False]
    prefix, table = [{"t": "BEGIN"}], {"t": 1}
    monkeypatch.setattr(L, "field_mask", lambda *a: ["fallback", a])
    assert V._cached_mask(lambda *a: None, prefix, table)("OP", "kind", []) == ["fallback", (prefix, "OP", "kind", table)]


def test_shape_key_sees_vertices_faces_and_part_order():
    from types import SimpleNamespace as NS
    import numpy as np

    def part(faces, shift=0.):
        return NS(mesh=NS(verts=np.eye(4, 3) + shift, faces=faces))

    a, b, c = part([(0, 1, 2)]), part([(0, 2, 1)]), part([(0, 1, 2)], 1e-12)
    keys = [V._shape_key(x) for x in ([a], [b], [c], [a, b], [b, a])]
    assert len(set(keys)) == 5 and V._shape_key([part([(0, 1, 2)])]) == keys[0]


def test_reference_op_prefix_reuses_shared_builds_with_distinct_suffixes():
    from polyzero.kernel import build
    from polyzero.kernel.build import BuildCache

    root = _box()
    root.ops.append(Op("xform", {"translate": [0.25, 0., 0.]}))
    p = _program(root)
    other = _box()
    other.ops.append(Op("xform", {"translate": [-0.25, 0., 0.]}))
    q = _program(other)
    cache = BuildCache(CFG, prefix=True).prefix
    first = A.encode(p, CFG, c=C, op_prefix=cache)
    second = A.encode(q, CFG, c=C, op_prefix=cache)
    assert first == A.encode(p, CFG, c=C)
    assert second == A.encode(q, CFG, c=C)
    assert first != second
    for program in (p, q):
        got, = build(program, CFG, prefix=cache)
        want, = build(program, CFG)
        assert got.mesh.verts.tobytes() == want.mesh.verts.tobytes()
        assert got.frame.tobytes() == want.frame.tobytes()
    assert cache.reused > 0


def test_shape_reuses_colour_variants_and_distinguishes_geometry(monkeypatch):
    from polyzero.judge import soft

    program = _program(_box())
    program.palette.extend(["#102030", "#304050"])
    tokens = A.encode(program, CFG)
    root, prim = tokens[1:3]
    q = A.Q(tokens[0]["D"])

    def draws():
        return Draw(dict(root, colour=1), dict(root, colour=2),
                    dict(prim, size=q.vlog([.8, .8, .8], "size")), dict(prim, size=q.vlog([.9, .9, .9], "size")))

    ref = V.label_program("reuse-shape", program, CFG, draws(), C, reuse=False)
    score = soft.score
    scored = []

    def track(*args, **kwargs):
        result = score(*args, **kwargs)
        scored.append(result["shape"])
        return result

    monkeypatch.setattr(soft, "score", track)
    actual = V.label_program("reuse-shape", program, CFG, draws(), C)
    labels = [r["label"] for r in actual if r["kind"] == "same" and r["error"] is None]
    assert actual == ref
    assert len(labels) == 4 and labels[0] == labels[1]
    assert len(set(labels)) == len(scored) == 3


@pytest.mark.parametrize("failure", [None, "before", "after"])
def test_dataset_canaries_gate_publication(tmp_path, monkeypatch, failure):
    from multiprocessing import get_context

    programs = tmp_path / "programs.jsonl"
    programs.write_text("")
    (tmp_path / "manifest.json").write_text(json.dumps({"canaries_sha256": "frozen"}))
    args = SimpleNamespace(programs=programs, out=tmp_path / "labels.jsonl", splits="train,val_a", limit=0,
                           workers=1, legacy=False)
    events = []

    def check(path, sha, workers, require_both):
        assert (Path(path), sha, workers, require_both) == (tmp_path / "canaries.jsonl", "frozen", 1, True)
        phase = "after" if events else "before"
        events.append(phase)
        return {"ok": phase != failure, "n": 2, "misses": ["changed"] if phase == failure else []}

    def pool(*args, **kwargs):
        events.append("labels")

        class EmptyPool:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def imap(self, *args, **kwargs):
                return iter(())

        return EmptyPool()

    monkeypatch.setattr(canary_check, "check", check)
    monkeypatch.setattr(type(get_context("spawn")), "Pool", pool)
    if failure is None:
        V.dataset_main(args)
    else:
        with pytest.raises(SystemExit) as error:
            V.dataset_main(args)
        assert error.value.code != 0
    assert events == (["before"] if failure == "before" else ["before", "labels", "after"])
    meta = json.loads(Path(str(args.out) + ".meta.json").read_text())
    assert meta["void"] == (failure is not None)
    assert args.out.exists() == (failure is None)


def test_one_sibling_is_original_rows_without_second_accepted():
    prog = _program(_box())
    real = A.encode(prog, CFG)[1]
    choices = [dict(real, colour=1), dict(real, mirror="x"), dict(real, colour=2), dict(real, mirror="y")]
    both = V.label_program("one-sibling", prog, CFG, Draw(*choices), C)
    one = V.label_program("one-sibling", prog, CFG, Draw(*choices), C, same_siblings=1)
    accepted = [r for r in both if r["t"] == 1 and r["kind"] == "same" and r["error"] != "illegal"]
    assert len(accepted) == 2
    expected = list(both)
    expected.remove(accepted[1])
    assert one == expected
