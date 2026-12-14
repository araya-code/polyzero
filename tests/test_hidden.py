"""M1.3 hidden-geometry gate (D27): honest stacking passes, buried junk fails."""
import numpy as np
import pytest

from helpers import CFG, part, prim, program, xform
from polyzero.bench.m1_targets import load_targets
from polyzero.judge.checks import check
from polyzero.judge.hidden import hidden_failures, measure
from polyzero.kernel import build


def solid(size, at, name):
    ops = [prim("box", size)] + ([xform(translate=at)] if any(at) else [])
    return part(name, ops)


def parts_of(*ps):
    return build(program(*ps), CFG)


def codes(parts):
    return {f.code for f in hidden_failures(parts, CFG)}


def test_all_45_targets_and_the_7_pass_with_margin():
    """Judge v1 (D48(1), advisor 14 Dec option B, limits (a')): the honest 45, the 7 and H1 pass, each rule with a
    margin (H2 is checked counts-only by Arjun, R7)."""
    from pathlib import Path
    from polyzero import ir
    root = Path(__file__).resolve().parents[1]
    items = [(name, parts) for name, prog, parts, _ in load_targets(CFG)]
    items += [(p.name, build(ir.load(p), CFG)) for p in sorted((root / "examples").glob("*.yaml"))]
    items += [(p.name, build(ir.load(p), CFG)) for p in sorted((root / "targets" / "h1").glob("h[0-9]*.yaml"))]
    worst = {"shell": 0.0, "coincident_shell": 0.0, "enclosed_area": 0.0, "overlap": 0.0}
    for name, parts in items:
        assert hidden_failures(parts, CFG) == [], name
        m = measure(parts, CFG)
        worst = {k: max(v, m[k]) for k, v in worst.items()}
    h = CFG["hidden"]
    assert worst["shell"] <= 0.90 < h["max_shell_fraction"]                      # honest worst .874 (H1 h05 flame core)
    assert worst["coincident_shell"] <= 0.35 < h["max_coincident_shell_fraction"]  # honest worst .350 (H1 h01 arch)
    assert worst["enclosed_area"] <= 0.7 * h["max_enclosed_area_fraction"]       # honest worst .158 (chest)
    assert worst["overlap"] == 0


def _block_sunk(sink):  # 0.08 x 0.08 x 0.3 block in a 0.5 m slab: buried share (0.0064 + 0.32 sink) / 0.1088
    return parts_of(solid((1, 1, 0.5), (0, 0, 0), "base"), solid((0.08, 0.08, 0.3), (0, 0, 0.5 - sink), "blk"))


def test_hidden_part_rule_both_sides_of_its_limit():
    # .29: top 1 cm above the slab (.912, passes: an accepted residual); .31: wholly inside (1.0)
    low, high = measure(_block_sunk(0.29), CFG), measure(_block_sunk(0.31), CFG)
    assert abs(low["shell"] - 0.912) < 0.02 and high["shell"] > 0.99
    assert low["shell"] < CFG["hidden"]["max_shell_fraction"] < high["shell"]
    assert codes(_block_sunk(0.29)) == set() and "hidden_part" in codes(_block_sunk(0.31))


def _coplanar(off):  # two 1 x 1 x 0.5 boxes, the second shifted off along x: coincident share 3 (1 - off) / 4
    return parts_of(solid((1, 1, 0.5), (0, 0, 0), "a"), solid((1, 1, 0.5), (off, 0, 0), "b"))


def test_duplicate_surface_rule_both_sides_of_its_limit():
    low, high = measure(_coplanar(0.55), CFG), measure(_coplanar(0.4), CFG)
    assert abs(low["coincident_shell"] - 0.3375) < 0.02 and abs(high["coincident_shell"] - 0.45) < 0.02
    assert low["coincident_shell"] < CFG["hidden"]["max_coincident_shell_fraction"] < high["coincident_shell"]
    assert "duplicate_surface" not in codes(_coplanar(0.55)) and "duplicate_surface" in codes(_coplanar(0.4))


def _hollow_box(*extra):  # 6 plates around an empty closed cavity (inner faces: enclosed)
    plates = [solid((1, 1, 0.05), (0, 0, 0), "floor"), solid((1, 1, 0.05), (0, 0, 0.95), "lid"),
              solid((0.05, 1, 0.9), (-0.475, 0, 0.05), "left"), solid((0.05, 1, 0.9), (0.475, 0, 0.05), "right"),
              solid((0.9, 0.05, 0.9), (0, -0.475, 0.05), "front"), solid((0.9, 0.05, 0.9), (0, 0.475, 0.05), "back")]
    return parts_of(*plates, *extra)


def test_hidden_area_rule_both_sides_of_its_limit():
    alone, diluted = _hollow_box(), _hollow_box(solid((2.5, 2.5, 0.3), (1.75, 0, 0), "slab"))
    a, d = measure(alone, CFG)["enclosed_area"], measure(diluted, CFG)["enclosed_area"]
    assert d < CFG["hidden"]["max_enclosed_area_fraction"] < a
    assert "hidden_area" in codes(alone) and "hidden_area" not in codes(diluted)


def test_buried_cube_matches_the_analytic_share():
    for f in (0.3, 0.5, 0.7):  # a 0.2 m cube sunk f of its height into a slab: hidden share (1 + 4 f) / 6
        parts = parts_of(solid((1, 1, 0.5), (0, 0, 0), "base"), solid((0.2, 0.2, 0.2), (0, 0, 0.5 - 0.2 * f), "cube"))
        assert abs(measure(parts, CFG)["shell"] - (1 + 4 * f) / 6) < 0.02, f


def test_twin_part_and_flush_decal_are_duplicate_surfaces():
    base = solid((1, 1, 0.5), (0, 0, 0), "base")
    for shift in (0.0, 0.0005, 0.002):  # at 2 mm the twin's side face shows: C .75, shell .875 < .95
        twin = solid((1, 1, 0.5), (shift, 0, 0), "twin")
        want = {"duplicate_surface"} if shift > 0.001 else {"duplicate_surface", "hidden_part"}
        assert want <= codes(parts_of(base, twin)), shift
    decal = solid((0.3, 0.3, 0.02), (0, 0, 0.48), "decal")
    assert {"duplicate_surface", "hidden_part"} <= codes(parts_of(base, decal))


def test_twenty_small_boxes_sunk_in_a_big_one_fail():
    rng = np.random.default_rng(0)
    minis = [solid((0.1, 0.1, rng.uniform(0.1, 0.9)), (rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9), 0), f"m{i}")
             for i in range(20)]
    parts = parts_of(solid((1, 1, 1), (0.5, 0.5, 0), "big"), *minis)
    assert "hidden_part" in codes(parts)  # Judge v1: wholly embedded boxes fail per part (embedded area is not gated model-wide)


def test_a_part_fully_inside_another_fails():
    parts = parts_of(solid((1, 1, 1), (0, 0, 0), "shell"), solid((0.4, 0.4, 0.6), (0, 0, 0.1), "junk"))
    assert "hidden_part" in codes(parts)


def test_tiny_box_inside_fails_but_the_same_box_on_top_passes():
    base = solid((1, 1, 1), (0, 0, 0), "base")
    assert "hidden_part" in codes(parts_of(base, solid((0.1, 0.1, 0.2), (0.0, 0.0, 0.3), "inside")))
    assert codes(parts_of(base, solid((0.1, 0.1, 0.2), (0.0, 0.0, 1.0), "on_top"))) == set()


def test_honest_stacking_passes():
    parts = parts_of(solid((1, 1, 0.3), (0, 0, 0), "a"), solid((0.6, 0.6, 0.3), (0, 0, 0.3), "b"),
                     solid((0.3, 0.3, 0.3), (0, 0, 0.6), "c"))
    assert hidden_failures(parts, CFG) == []


def test_same_part_overlap_fails():
    one = part("two", [prim("box", (1, 1, 1)), {"array": {"mode": "linear", "count": 2, "offset": [0.5, 0, 0]}}])
    try:
        parts = parts_of(one)
    except Exception:
        pytest.skip("kernel already refuses this overlap")
    assert "self_intersection" in codes(parts)


def test_junk_in_closed_cavity_fails():
    plates = [solid((1, 1, 0.05), (0, 0, 0), "floor"), solid((1, 1, 0.05), (0, 0, 0.95), "lid"),
              solid((0.05, 1, 0.9), (-0.475, 0, 0.05), "left"), solid((0.05, 1, 0.9), (0.475, 0, 0.05), "right"),
              solid((0.9, 0.05, 0.9), (0, -0.475, 0.05), "front"), solid((0.9, 0.05, 0.9), (0, 0.475, 0.05), "back")]
    parts = parts_of(*plates, solid((0.4, 0.4, 0.35), (0, 0, 0.05), "junk"))
    found = hidden_failures(parts, CFG)
    # Judge v1: caught by hidden_area (enclosed); the junk's own share is ~.82 (its bottom rests on the floor: contact),
    # under the .95 hidden_part limit
    assert {f.code for f in found} == {"hidden_area"}
    m = measure(parts, CFG)
    assert m["shell_part"] == "junk" and 0.78 < m["shell"] < CFG["hidden"]["max_shell_fraction"]


def test_examples_pass_hidden():  # also inside the margin test above
    from pathlib import Path
    from polyzero import ir
    for path in sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.yaml")):
        parts = build(ir.load(path), CFG)
        assert hidden_failures(parts, CFG) == [], path.name


def test_subpixel_exposed_box_counts_as_seen():
    # 0.002 m box on a 1 m base: each face is far under 1 px^2 at 512 px (a pixel is ~4 mm)
    parts = parts_of(solid((1, 1, 1), (0, 0, 0), "base"), solid((0.002, 0.002, 0.002), (0, 0, 1.0), "speck"))
    assert measure(parts, CFG)["area"] == 0


def test_check_runs_the_gate_unless_told_not_to():
    parts = parts_of(solid((1, 1, 1), (0, 0, 0), "shell"), solid((0.4, 0.4, 0.6), (0, 0, 0.1), "junk"))
    prog = program(solid((1, 1, 1), (0, 0, 0), "shell"), solid((0.4, 0.4, 0.6), (0, 0, 0.1), "junk"))
    assert any(f.code == "hidden_part" for f in check(parts, prog, CFG))
    assert not any(f.code.startswith("hidden") for f in check(parts, prog, CFG, hidden=False))
