"""M2 step 6, writer medieval-A: generators for wooden_cart, weapon_rack, shield, candelabra, cauldron, throne.
Follows tests/test_gen.py (the pilot). Fast tests run by default; the 50-seed yield sweep is @pytest.mark.slow.
Blender parity FAILS (not skips) when POLYZERO_REQUIRE_BLENDER=1 and Blender is missing."""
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
from polyzero.gen.grammar import contact_assert, flush_assert
from polyzero.judge.checks import check, topology
from polyzero.kernel import build

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "polyzero" / "gen"
EXPECTED = {"wooden_cart": ("small", "medium"), "weapon_rack": ("small", "medium"), "shield": ("tiny", "small"),
            "candelabra": ("tiny", "small"), "cauldron": ("tiny", "small"), "throne": ("small", "medium")}
TAGS = {"wooden_cart": ("array", "tilted", "thin", "open_frame", "hierarchy"),
        "weapon_rack": ("array", "tilted", "thin", "open_frame", "hierarchy"),
        "shield": ("array", "hierarchy"),
        "candelabra": ("array", "thin", "axisym", "hierarchy"),
        "cauldron": ("array", "tilted", "thin", "axisym", "open_frame", "hierarchy"),
        "throne": ("array", "tilted", "hierarchy")}
CELLS = [(k, b, p) for k, bs in EXPECTED.items() for b in bs for p in PRESETS]
MY_FILES = [GEN / "parts_medieval_a.py"] + [GEN / "kinds" / f"{k}.py" for k in EXPECTED]


def _require_blender():
    if not BLENDER.exists():
        if os.environ.get("POLYZERO_REQUIRE_BLENDER") == "1":
            pytest.fail(f"POLYZERO_REQUIRE_BLENDER=1 but no Blender at {BLENDER}")
        pytest.skip(f"no Blender at {BLENDER}")


# ---------------------------------------------------------------- registry and determinism

def test_registry_has_the_medieval_a_kinds():
    kinds = registry()
    for kind, budgets in EXPECTED.items():
        mod = kinds[kind]
        assert mod.KIND == kind and mod.FAMILY == "medieval_fantasy"
        assert tuple(mod.BUDGETS) == budgets, kind
        assert tuple(mod.TAGS) == TAGS[kind], kind


def test_same_seed_same_program():
    for kind, budget, preset in CELLS:
        a, b = generate(kind, budget, preset, 7), generate(kind, budget, preset, 7)
        assert ir.canonical_hash(a, CFG) == ir.canonical_hash(b, CFG), (kind, budget, preset)
    for kind, budgets in EXPECTED.items():
        hashes = [ir.canonical_hash(generate(kind, budgets[-1], "varied", s), CFG) for s in range(6)]
        assert len(dict.fromkeys(hashes)) == 6, kind


def test_plain_preset_still_varies():
    for kind, budget, preset in CELLS:
        if preset != "plain":
            continue
        hashes = [ir.canonical_hash(generate(kind, budget, preset, s), CFG) for s in range(8)]
        assert len(dict.fromkeys(hashes)) >= 6, (kind, budget)


HASH_SCRIPT = """
import json
from polyzero import ir
from polyzero.config import load_config
from polyzero.gen import PRESETS, generate, registry
cfg = load_config()
out = {}
for kind in %r:
    mod = registry()[kind]
    for budget in mod.BUDGETS:
        for preset in PRESETS:
            for seed in (0, 1):
                out[f"{kind}/{budget}/{preset}/{seed}"] = ir.canonical_hash(generate(kind, budget, preset, seed), cfg)
print("HASHES" + json.dumps(out, sort_keys=True))
""" % (list(EXPECTED),)


def _hashes(seed):
    env = dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONPATH=str(ROOT), OMP_NUM_THREADS="4")
    res = subprocess.run([sys.executable, "-c", HASH_SCRIPT], capture_output=True, text=True, env=env,
                         check=True, cwd=ROOT)
    line = next(x for x in res.stdout.splitlines() if x.startswith("HASHES"))
    return json.loads(line[len("HASHES"):])


def test_same_seed_same_hash_under_both_hash_seeds():
    h0, h1 = _hashes(0), _hashes(1)
    assert len(h0) == 2 * len(CELLS)
    assert h0 == h1
    here = {}
    for kind, budget, preset in CELLS:
        for seed in (0, 1):
            here[f"{kind}/{budget}/{preset}/{seed}"] = ir.canonical_hash(generate(kind, budget, preset, seed), CFG)
    assert here == h0


def test_no_sets_in_my_generator_files():
    """Set order follows PYTHONHASHSEED: these files build no set at all (literal, comprehension, set())."""
    bad = []
    for path in MY_FILES:
        assert path.exists(), path
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            if isinstance(node, (ast.Set, ast.SetComp)):
                bad.append(f"{path.name}:{node.lineno}")
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                  and node.func.id in ("set", "frozenset")):
                bad.append(f"{path.name}:{node.lineno}")
    assert bad == []


# ---------------------------------------------------------------- contact, flush, attachment

@pytest.mark.parametrize("kind,budget,preset", CELLS)
def test_generated_programs_pass_contact_flush_and_attachment(kind, budget, preset):
    for seed in range(3):
        prog = generate(kind, budget, preset, seed)
        parts = build(prog, CFG)
        contact_assert(parts, CFG)
        flush_assert(parts, CFG)
        assert not [f for f in check(parts, prog, CFG, hidden=False, intersect=False) if f.code == "floating_part"]
        assert prog.budget == budget and 3 <= len(prog.palette) <= 6
        lo = min(float(p.mesh.verts[:, 2].min()) for p in parts)
        assert abs(lo) < 1e-3, (kind, budget, preset, seed, lo)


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
    with tempfile.TemporaryDirectory(dir=ROOT / "out" / "gen_medieval_a") as folder:
        job_path, out_path = Path(folder) / "job.json", Path(folder) / "out.json"
        job_path.write_text(json.dumps(job), encoding="utf-8")
        run_blender(parity.WORKER, [job_path, out_path], CFG)
        results = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(results) == len(entries) == 20 * len(EXPECTED)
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
    included), each node's world transform = the kernel frame in glTF axes, glb triangles = kernel triangles."""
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
        assert sorted(nodes) == sorted(p.name for p in parts)
        gltf = _glb_json(glb)
        assert sorted(n["name"] for n in gltf["nodes"]) == sorted(nodes)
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
