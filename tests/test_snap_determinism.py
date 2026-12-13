"""D44(11): the snap's choice of floating part must not depend on set iteration order (PYTHONHASHSEED). Mirror twins
have equal gaps; the tie goes to the lower name, and the refine counts the tie (snap_ties, report only)."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from polyzero import ir
from polyzero.config import load_config
from polyzero.kernel import build
from polyzero.search import refine as R
from polyzero.search.contact import gaps

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config()


def _parts():
    """A base with floating parts at equal gaps: pa (+x side) and pb (+y side) are different parts that tie (the tank's
    p13 / p16 case), and the mirrored pair m0 / m0.mirror_x ties too."""
    box = {"prim": {"type": "box", "size": [0.2, 0.2, 0.2]}}
    prog = ir.from_dict({"object": "t", "polyir_version": 1, "palette": ["#FFFFFF"], "budget": "tiny", "parts": [
        {"name": "base", "color": 0, "ops": [{"prim": {"type": "box", "size": [0.4, 0.4, 0.2]}},
                                             {"xform": {"translate": [0, 0, 0.1]}}]},
        {"name": "pa", "color": 0, "ops": [box, {"xform": {"translate": [0.35, 0, 0.1]}}]},
        {"name": "pb", "color": 0, "ops": [box, {"xform": {"translate": [0, 0.35, 0.1]}}]},
        {"name": "m0", "color": 0, "mirror": "x", "ops": [box, {"xform": {"translate": [0.45, -0.5, 0.1]}}]}]})
    return build(prog, CFG)


class _Reversed(set):
    def __iter__(self):
        return iter(sorted(super().__iter__(), reverse=True))


def test_gaps_is_independent_of_the_floating_order():
    parts = _parts()
    names = ["m0", "m0.mirror_x", "pa", "pb"]
    outs = [gaps(parts, f) for f in (names, names[::-1], set(names), _Reversed(names))]
    for o in outs[1:]:
        assert list(o) == list(outs[0])
        assert all(o[k][0] == outs[0][k][0] and o[k][2] == outs[0][k][2] for k in o)


def test_contact_breaks_an_exact_tie_by_name_and_counts_it():
    parts = _parts()
    for floating in (["pb", "pa"], ["pa", "pb"], _Reversed(["pa", "pb"])):
        stub = SimpleNamespace(rc={"snap_overshoot_m": 0.0}, snap_ties=0,
                               _move=lambda x, ps, name, world: (name, tuple(np.round(world, 6))))
        moved = R._Search._contact(stub, None, parts, floating)
        assert moved[0] == "pa" and stub.snap_ties == 1


SCRIPT = """
import json
from tests.test_snap_determinism import _parts
from polyzero.search import refine as R
from polyzero.search.contact import gaps
from types import SimpleNamespace
parts = _parts()
floating = {"pa", "pb"}
stub = SimpleNamespace(rc={"snap_overshoot_m": 0.0}, snap_ties=0, _move=lambda x, ps, name, world: [name, list(world)])
print(json.dumps([list(gaps(parts, floating)), R._Search._contact(stub, None, parts, floating), stub.snap_ties]))
"""


def test_the_pick_is_the_same_under_two_hash_seeds():
    outs = []
    for seed in map(str, range(8)):  # the unfixed code gives pa for 0-3 and pb for 4 (Python 3.14)
        env = dict(os.environ, PYTHONHASHSEED=seed)
        outs.append(subprocess.run([sys.executable, "-c", SCRIPT], cwd=ROOT, env=env, capture_output=True,
                                   text=True, check=True).stdout)
    assert len(set(outs)) == 1
    assert json.loads(outs[0])[1][0] == "pa"
