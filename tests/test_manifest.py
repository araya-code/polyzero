"""M2 step 9: stage manifest, pipeline contract v1 (polyzero/blender/manifest.py), no Blender needed."""
import json
from pathlib import Path

import numpy as np
import pytest

from helpers import CFG, part, prim, program, xform
from polyzero import ir
from polyzero.blender import manifest as M
from polyzero.kernel import build

ROOT = Path(__file__).resolve().parents[1]
# never targets/h1 or targets/h2 (D45 R7 isolation)
PROGRAMS = sorted((ROOT / "examples").glob("*.yaml")) + sorted((ROOT / "docs/m1_8/ref_cpu16/progs").rglob("*.yaml"))


def _prog():
    return program(part("body", [prim(), xform(translate=(2, 0, 0))], mirror="x"),
                   part("lid", [prim(), xform(translate=(0, 0, 1))], parent="body"))


def test_nodes_match_the_kernel_build():
    p = _prog()
    m = M.manifest(p, CFG, roles={"lid": "cover"})
    parts = build(M.canonical_program(p, CFG), CFG)
    assert [n["name"] for n in m["nodes"]] == [x.name for x in parts]
    nodes = {n["name"]: n for n in m["nodes"]}
    assert nodes["body.mirror_x"]["source"] == "body" and nodes["body.mirror_x"]["reflected"] == ["x"]
    assert nodes["body"]["reflected"] == [] and nodes["body"]["part_mirror"] == "x"
    assert nodes["lid.mirror_x"]["parent"] == "body.mirror_x" and nodes["lid.mirror_x"]["reflected"] == ["x"]
    assert nodes["lid.mirror_x"]["part_mirror"] == "none"  # inherited from the mirrored parent
    assert nodes["lid"]["role"] == "cover" and nodes["body"]["role"] is None
    for x in parts:
        n = nodes[x.name]
        assert np.allclose(n["frame"], x.frame.ravel(), atol=1e-6)
        assert n["pivot"] == n["frame"][3::4][:3]
        assert n["pivot_glb"] == M.to_glb(n["pivot"])
    assert nodes["lid"]["pivot_glb"] == [2.0, 1.0, 0.0]  # PolyIR (2, 0, 1) -> glTF (2, 1, -0)
    assert m["tris"] == sum(n["tris"] for n in m["nodes"]) > 0
    assert m["program_hash"] == ir.canonical_hash(p, CFG) and m["glb_sha256"] is None
    tier = CFG["budget_tiers"][m["budget"]["tier"]]
    assert m["budget"]["tris"] == list(tier["tris"]) and m["budget"]["max_parts"] == tier["max_parts"]


def test_palette_is_the_canonical_one():
    p = _prog()
    p.palette = ["#aabbcc"]
    m = M.manifest(p, CFG)
    assert m["palette"] == [{"slot": 0, "colour": "#AABBCC", "glb_material": "pz_0_AABBCC"}]


def test_deterministic_and_written_beside_the_glb(tmp_path):
    src = ROOT / "examples" / "well.yaml"
    glb = tmp_path / "well.glb"
    glb.write_bytes(b"glTF fake")
    dest = M.write(src, CFG, glb)
    assert dest == tmp_path / "well.stage.json" == M.path_for(glb)
    first = dest.read_bytes()
    M.write(ir.load(src), CFG, glb)
    assert dest.read_bytes() == first
    m = json.loads(first)
    assert m["object"] == "well" and m["stage"] == "mesh" and m["manifest_version"] == M.MANIFEST_VERSION
    assert [c["colour"] for c in m["palette"]] == ir.canonical(ir.load(src), CFG)["palette"]
    assert m["axes"]["glb"]["up"] == "+Y" and m["axes"]["polyir"]["front"] == "-Y"
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("path", PROGRAMS, ids=lambda p: p.stem)
def test_every_example_and_reference_program(path):
    """A manifest failure would turn into export_ok=False at a gate: every known program must give one."""
    m = M.manifest(path, CFG)
    names = [x.name for x in build(M.canonical_program(path, CFG), CFG)]
    assert [n["name"] for n in m["nodes"]] == names and len(set(names)) == len(names)
    assert {n["source"] for n in m["nodes"]} == {p.name for p in ir.load(path).parts}
