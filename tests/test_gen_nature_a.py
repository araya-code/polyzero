"""M2 step 6, writer nature-A: broadleaf_tree, palm_tree, dead_tree, rock_cluster, rock_arch, bush.
Follows tests/test_gen.py (step 4): fast tests run by default; the 50-seed yield sweep is @pytest.mark.slow.
Blender parity FAILS (not skips) when POLYZERO_REQUIRE_BLENDER=1 and Blender is missing."""
import ast
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from helpers import BLENDER, CFG
from polyzero import ir
from polyzero.gen import PRESETS, generate, registry
from polyzero.gen.grammar import contact_assert, flush_assert
from polyzero.judge.checks import check, topology
from polyzero.kernel import build

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "polyzero" / "gen"
MINE = [GEN / "parts_nature_a.py", GEN / "kinds" / "__init__.py"] + [
    GEN / "kinds" / f"{k}.py" for k in ("broadleaf_tree", "palm_tree", "dead_tree", "rock_cluster", "rock_arch",
                                        "bush")]
EXPECTED = {"broadleaf_tree": ("small", "medium"), "palm_tree": ("small", "medium"),
            "dead_tree": ("tiny", "small"), "rock_cluster": ("tiny", "small"),
            "rock_arch": ("small", "medium"), "bush": ("tiny", "small")}
TAGS = {"broadleaf_tree": ("tilted", "hierarchy"), "palm_tree": ("array", "tilted", "thin", "hierarchy"),
        "dead_tree": ("tilted", "thin", "open_frame", "hierarchy"), "rock_cluster": ("tilted",),
        "rock_arch": ("tilted", "open_frame", "hierarchy"), "bush": ("array", "hierarchy")}
CELLS = [(k, b, p) for k, bs in EXPECTED.items() for b in bs for p in PRESETS]


def _require_blender():
    if not BLENDER.exists():
        if os.environ.get("POLYZERO_REQUIRE_BLENDER") == "1":
            pytest.fail(f"POLYZERO_REQUIRE_BLENDER=1 but no Blender at {BLENDER}")
        pytest.skip(f"no Blender at {BLENDER}")


# ---------------------------------------------------------------- registry and determinism

def test_registry_has_the_nature_a_kinds():
    kinds = registry()
    for kind, budgets in EXPECTED.items():
        mod = kinds[kind]
        assert mod.FAMILY == "nature" and mod.BUDGETS == budgets and mod.TAGS == TAGS[kind], kind


def test_same_seed_same_program_and_seeds_differ():
    for kind, budget, preset in CELLS[::2]:
        a, b = generate(kind, budget, preset, 7), generate(kind, budget, preset, 7)
        assert ir.canonical_hash(a, CFG) == ir.canonical_hash(b, CFG), (kind, budget, preset)
    for kind, budgets in EXPECTED.items():
        hashes = [ir.canonical_hash(generate(kind, budgets[0], "plain", s), CFG) for s in range(6)]
        assert len(dict.fromkeys(hashes)) == 6, kind       # plain still varies


HASH_SCRIPT = """
import json, sys
from polyzero import ir
from polyzero.config import load_config
from polyzero.gen import PRESETS, generate, registry
cfg = load_config()
out = {}
for kind in sys.argv[1].split(","):
    for budget in registry()[kind].BUDGETS:
        for preset in PRESETS:
            for seed in (0, 1):
                out[f"{kind}/{budget}/{preset}/{seed}"] = ir.canonical_hash(generate(kind, budget, preset, seed), cfg)
print("HASHES" + json.dumps(out, sort_keys=True))
"""


def _hashes(seed):
    env = dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONPATH=str(ROOT), OMP_NUM_THREADS="4")
    res = subprocess.run([sys.executable, "-c", HASH_SCRIPT, ",".join(EXPECTED)], capture_output=True, text=True,
                         env=env, check=True, cwd=ROOT)
    line = next(x for x in res.stdout.splitlines() if x.startswith("HASHES"))
    return json.loads(line[len("HASHES"):])


def test_same_seed_same_hash_under_both_hash_seeds():
    h0, h1 = _hashes(0), _hashes(1)
    assert len(h0) == 2 * len(CELLS)
    assert h0 == h1


def test_no_sets_in_my_files():
    """Set order follows PYTHONHASHSEED: none of the nature-A files builds a set (literal, comprehension, set())."""
    bad = []
    for path in MINE:
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            if isinstance(node, (ast.Set, ast.SetComp)):
                bad.append(f"{path.name}:{node.lineno}")
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                  and node.func.id in ("set", "frozenset")):
                bad.append(f"{path.name}:{node.lineno}")
    assert bad == []


# ---------------------------------------------------------------- contact / flush / no floating part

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
    with tempfile.TemporaryDirectory(dir=ROOT / "out" / "gen_nature_a") as folder:
        job_path, out_path = Path(folder) / "job.json", Path(folder) / "out.json"
        job_path.write_text(json.dumps(job), encoding="utf-8")
        run_blender(parity.WORKER, [job_path, out_path], CFG)
        results = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(results) == len(entries) == 20 * len(EXPECTED)
    bad = [(i, entries[i]["program"]["object"], b) for i, (e, r) in enumerate(zip(entries, results))
           if (b := parity._compare(e, r, CFG))]
    assert bad == []
