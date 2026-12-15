"""M2 step 4: procedural generators (polyzero/gen). Fast tests run by default; the 50-seed yield sweep is
@pytest.mark.slow. Blender parity follows tests/test_blender.py and FAILS (not skips) when
POLYZERO_REQUIRE_BLENDER=1 and Blender is missing."""
import ast
import json
import multiprocessing as mp
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from helpers import BLENDER, CFG
from polyzero import ir
from polyzero.gen import PRESETS, generate, registry
from polyzero.gen.grammar import (Blueprint, GenError, PartSpec, T, contact_assert, flush_assert, flush_faces)
from polyzero.judge.checks import check, topology
from polyzero.kernel import build

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "polyzero" / "gen"
EXPECTED = {"treasure_chest": ("tiny", "small"), "fence_section": ("tiny", "small"),
            "pine_tree": ("tiny", "small"), "rocket": ("tiny", "small", "medium")}
CELLS = [(k, b, p) for k, bs in EXPECTED.items() for b in bs for p in PRESETS]
COLOURS = {"a": "#AA0000", "b": "#00AA00", "c": "#0000AA"}


def _require_blender():
    if not BLENDER.exists():
        if os.environ.get("POLYZERO_REQUIRE_BLENDER") == "1":
            pytest.fail(f"POLYZERO_REQUIRE_BLENDER=1 but no Blender at {BLENDER}")
        pytest.skip(f"no Blender at {BLENDER}")


# ---------------------------------------------------------------- registry and determinism

def test_registry_matches_the_pilot_table():
    kinds = registry()
    assert {k: kinds[k].BUDGETS for k in EXPECTED} == EXPECTED  # step 6 merges add kinds; the pilots stay as they were
    assert "array" in kinds["treasure_chest"].TAGS and "open_frame" in kinds["fence_section"].TAGS
    assert {"tilted", "thin", "axisym"} <= set(kinds["rocket"].TAGS)


def test_same_seed_same_program():
    for kind, budget, preset in CELLS[::2]:
        a, b = generate(kind, budget, preset, 7), generate(kind, budget, preset, 7)
        assert ir.canonical_hash(a, CFG) == ir.canonical_hash(b, CFG), (kind, budget, preset)
    hashes = {ir.canonical_hash(generate("rocket", "small", "varied", s), CFG) for s in range(6)}
    assert len(hashes) == 6


HASH_SCRIPT = """
import json
from polyzero import ir
from polyzero.config import load_config
from polyzero.gen import PRESETS, generate, registry
cfg = load_config()
out = {}
for kind, mod in registry().items():
    for budget in mod.BUDGETS:
        for preset in PRESETS:
            for seed in (0, 1):
                out[f"{kind}/{budget}/{preset}/{seed}"] = ir.canonical_hash(generate(kind, budget, preset, seed), cfg)
print("HASHES" + json.dumps(out, sort_keys=True))
"""


def _hashes(seed):
    env = dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONPATH=str(ROOT), OMP_NUM_THREADS="4")
    res = subprocess.run([sys.executable, "-c", HASH_SCRIPT], capture_output=True, text=True, env=env,
                         check=True, cwd=ROOT)
    line = next(x for x in res.stdout.splitlines() if x.startswith("HASHES"))
    return json.loads(line[len("HASHES"):])


def test_same_seed_same_hash_under_both_hash_seeds():
    h0, h1 = _hashes(0), _hashes(1)
    assert len(h0) == 2 * 3 * sum(len(m.BUDGETS) for m in registry().values())  # every registered kind, not only the pilots
    assert h0 == h1


def test_no_sets_in_the_generator_package():
    """Set order follows PYTHONHASHSEED: polyzero/gen builds no set at all (literal, comprehension, set())."""
    bad = []
    for path in sorted(GEN.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            if isinstance(node, (ast.Set, ast.SetComp)):
                bad.append(f"{path.name}:{node.lineno}")
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                  and node.func.id in ("set", "frozenset")):
                bad.append(f"{path.name}:{node.lineno}")
    assert bad == []


# ---------------------------------------------------------------- grammar asserts

def _bp(*specs):
    bp = Blueprint("test", "tiny", COLOURS)
    for s in specs:
        bp.add(s)
    return bp


def _host():
    return PartSpec("host", "body", None, "a", {"type": "box", "size": [1.0, 1.0, 1.0]})


def test_contact_assert_rejects_a_floating_part():
    bp = _bp(_host(), PartSpec("lid", "lid", "host", "b", {"type": "box", "size": [0.5, 0.5, 0.2]},
                               world=T(0, 0, 1.05)),
             PartSpec("knob", "knob", "host", "c", {"type": "box", "size": [0.2, 0.2, 0.2]}, world=T(0, 0, 1.0)))
    with pytest.raises(GenError, match="contact"):
        bp.emit(CFG)


@pytest.mark.parametrize("case", ["flush_top", "duplicate", "near_duplicate"])
def test_flush_assert_rejects_coplanar_cross_part_faces(case):
    if case == "flush_top":      # a plate sunk so its top is flush with the host's top
        child = PartSpec("plate", "trim", "host", "b", {"type": "box", "size": [0.4, 0.4, 0.1]}, world=T(0, 0, 0.9))
    elif case == "duplicate":    # the same box twice
        child = PartSpec("twin", "trim", "host", "b", {"type": "box", "size": [1.0, 1.0, 1.0]})
    else:                        # a copy within 1 mm
        child = PartSpec("twin", "trim", "host", "b", {"type": "box", "size": [1.0, 1.0, 1.0]},
                         world=T(0.0004, 0, 0))
    bp = _bp(_host(), child, PartSpec("knob", "knob", "host", "c", {"type": "box", "size": [0.2, 0.2, 0.2]},
                                      world=T(0, -0.55, 0.3)))
    with pytest.raises(GenError, match="flush faces"):
        bp.emit(CFG)


@pytest.mark.parametrize("case", ["stacked", "buried"])
def test_flush_assert_allows_stacked_and_buried_contact(case):
    z = 1.0 if case == "stacked" else 0.95     # stacked: opposite normals touch; buried: the sunk face is inside
    bp = _bp(_host(), PartSpec("lid", "lid", "host", "b", {"type": "box", "size": [0.6, 0.6, 0.2]}, world=T(0, 0, z)),
             PartSpec("knob", "knob", "lid", "c", {"type": "box", "size": [0.1, 0.1, 0.1]}, world=T(0, 0, z + 0.15)))
    prog, built = bp.emit(CFG)
    assert flush_faces(built, CFG) == []
    assert not [f for f in check(built, prog, CFG, hidden=False) if f.code == "floating_part"]


@pytest.mark.parametrize("kind,budget,preset", CELLS)
def test_generated_programs_pass_contact_flush_and_attachment(kind, budget, preset):
    for seed in range(3):
        prog = generate(kind, budget, preset, seed)
        parts = build(prog, CFG)
        contact_assert(parts, CFG)
        flush_assert(parts, CFG)
        assert not [f for f in check(parts, prog, CFG, hidden=False, intersect=False) if f.code == "floating_part"]
        assert prog.budget == budget and 3 <= len(prog.palette) <= 6


# ---------------------------------------------------------------- codec

@pytest.mark.parametrize("kind,budget,preset", CELLS)
def test_codec_round_trip_on_a_sample(kind, budget, preset):
    from polyzero.gen.report import evaluate
    row = evaluate((kind, budget, preset, 11))
    assert row["built"], row.get("error")
    if not row["yielded"]:
        pytest.skip(f"seed 11 does not yield ({row['failures']}); the yield bar is the slow test")
    c = row["codec"]
    assert c["ok"], c
    assert c["iou"] >= 0.995 and c["gates"], c


# ---------------------------------------------------------------- yield (slow)

@pytest.fixture(scope="module")
def sweep():
    from polyzero.gen.report import _init, gate_row
    jobs = [(k, b, p, s) for (k, b, p) in CELLS for s in range(50)]
    with mp.get_context("spawn").Pool(4, initializer=_init) as pool:
        rows = pool.map(gate_row, jobs, chunksize=4)
    out = {}
    for (k, b, p, s), error, fails in rows:
        out.setdefault((k, b, p), []).append((s, error, fails))
    return out


@pytest.mark.slow
@pytest.mark.parametrize("kind,budget,preset", CELLS)
def test_yield_at_least_90_percent_on_50_seeds(sweep, kind, budget, preset):
    rows = sweep[(kind, budget, preset)]
    good = [s for s, error, fails in rows if error is None and not fails]
    misses = [(s, error or fails) for s, error, fails in rows if error is not None or fails]
    assert len(good) >= 45, misses


# ---------------------------------------------------------------- Blender parity

def _parity_programs(per_kind=20):
    out = []
    for kind, budgets in EXPECTED.items():
        cells = [(b, p) for b in budgets for p in PRESETS]
        for i in range(per_kind):
            b, p = cells[i % len(cells)]
            out.append(generate(kind, b, p, 100 + i))
    return out


def test_blender_parity_on_twenty_programs_per_kind():
    _require_blender()
    from polyzero.blender import parity
    from polyzero.blender.run import run_blender
    entries = []
    for prog in _parity_programs():
        canon = ir.canonical(prog, CFG)
        parts = build(ir.from_dict(canon), CFG)
        topo = [topology(p.mesh, CFG["weld_distance_m"]) for p in parts]
        assert not any(topo), (prog.object, topo)
        entries.append({"program": canon, "accepted": True, "glb": True, "parts": parts, "topology": topo})
    job = {"config": CFG, "programs": [{k: e[k] for k in ("program", "accepted", "glb")} for e in entries]}
    with tempfile.TemporaryDirectory() as folder:
        job_path, out_path = Path(folder) / "job.json", Path(folder) / "out.json"
        job_path.write_text(json.dumps(job), encoding="utf-8")
        run_blender(parity.WORKER, [job_path, out_path], CFG)
        results = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(results) == len(entries) == 80
    bad = [(i, entries[i]["program"]["object"], b) for i, (e, r) in enumerate(zip(entries, results))
           if (b := parity._compare(e, r, CFG))]
    assert bad == []


def _glb_json(path):
    data = Path(path).read_bytes()
    assert data[:4] == b"glTF"
    size = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + size])


def _trs(node):
    m = np.eye(4)
    if "matrix" in node:
        return np.array(node["matrix"], dtype=float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m[:3, :3] = r * np.array(node.get("scale", [1.0, 1.0, 1.0]))
    m[:3, 3] = node.get("translation", [0.0, 0.0, 0.0])
    return m


C = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])  # PolyIR (x, y, z) -> glTF (x, z, -y)


@pytest.mark.parametrize("kind", list(EXPECTED))
def test_glb_nodes_transforms_and_tris(kind, tmp_path):
    """compile_program on generated programs: glb node names = manifest nodes = kernel parts (mirror copies
    included), each node's world transform (glTF TRS composed down the tree) = the kernel frame in glTF axes,
    glb triangles = kernel triangles."""
    _require_blender()
    from polyzero.blender import run
    for budget in EXPECTED[kind][::-1][:2]:
        prog = generate(kind, budget, "hard", 3)
        source = tmp_path / f"{kind}_{budget}.yaml"
        ir.save(prog, source)
        glb = tmp_path / f"{kind}_{budget}.glb"
        run.compile_program(source, [glb], CFG)
        man = json.loads((tmp_path / f"{kind}_{budget}.stage.json").read_text())
        parts = build(ir.from_dict(ir.canonical(prog, CFG)), CFG)
        nodes = {n["name"]: n for n in man["nodes"]}
        assert set(nodes) == {p.name for p in parts}
        gltf = _glb_json(glb)
        assert {n["name"] for n in gltf["nodes"]} == set(nodes)
        parent = {c: i for i, n in enumerate(gltf["nodes"]) for c in n.get("children", [])}

        def world(i):
            m = _trs(gltf["nodes"][i])
            return world(parent[i]) @ m if i in parent else m

        for i, node in enumerate(gltf["nodes"]):
            want = nodes[node["name"]]
            w = world(i)
            assert w[:3, 3] == pytest.approx(want["pivot_glb"], abs=1e-4), node["name"]
            frame = np.array(want["frame"]).reshape(4, 4)
            assert w[:3, :3] == pytest.approx(C @ frame[:3, :3] @ C.T, abs=1e-4), node["name"]
            gp = gltf["nodes"][parent[i]]["name"] if i in parent else None
            assert gp == want["parent"]
        tris = 0
        for mesh in gltf["meshes"]:
            for prim in mesh["primitives"]:
                tris += gltf["accessors"][prim["indices"]]["count"] // 3
        assert tris == sum(len(f) - 2 for p in parts for f in p.mesh.faces) == man["tris"]
