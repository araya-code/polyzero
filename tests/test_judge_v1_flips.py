"""Judge v1 (D48(1), advisor 14 Dec decisions (a) then (a'): limits .95 / .40 / .30): the documented verdict flips of
the v1 rescore. These builder outputs passed under v0 (H1 PASS and M1.8 PASS stand, D44(12), not re-gated); under v1
they fail for what v1 was built to catch: a part 97 % inside others, or same-direction coincident shells .44-.47
(honest worst over the 45, the 7 and H1: shell .874, C .350)."""
from pathlib import Path

import pytest

from helpers import CFG
from polyzero import ir
from polyzero.judge.hidden import hidden_failures, measure
from polyzero.kernel import build

ROOT = Path(__file__).resolve().parents[1] / "docs" / "m1_8"
FLIPS = {
    "pregate2/gate_s0/progs/02_horned_helmet": {"hidden_part"},        # shell .968
    "pregate2/gate_s0/progs/33_standing_torch": {"duplicate_surface"},  # C .470
    "pregate2/gate_s0/progs/34_candelabra": {"duplicate_surface"},      # C .440
}


@pytest.mark.parametrize("path", sorted(FLIPS))
def test_documented_v1_flip(path):
    prog = ir.load(ROOT / f"{path}.yaml")
    assert {f.code for f in hidden_failures(build(prog, CFG), CFG)} == FLIPS[path]


def test_h07_anvil_sits_on_the_hidden_part_limit():
    """H1 h07_anvil (builder output): worst shell .9504 against the .95 limit; its verdict is float-sensitive, so the
    value is pinned, not the verdict (reported to the advisor 14 Dec)."""
    m = measure(build(ir.load(ROOT / "h1_gate/cpu16_s0/progs/h07_anvil.yaml"), CFG), CFG)
    assert abs(m["shell"] - CFG["hidden"]["max_shell_fraction"]) < 0.005
