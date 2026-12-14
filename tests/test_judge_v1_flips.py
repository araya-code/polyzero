"""Judge v1 (D48(1), advisor 14 Dec decision (a)): the documented verdict flips of the v1 rescore. These builder
outputs passed under v0 (H1 PASS and M1.8 PASS stand, D44(12), not re-gated); under v1 they fail for what v1 was
built to catch: parts 85-92 % inside others, or same-direction coincident shells .33-.47 (hand targets: .742 / .233)."""
from pathlib import Path

import pytest

from helpers import CFG
from polyzero import ir
from polyzero.judge.hidden import hidden_failures
from polyzero.kernel import build

ROOT = Path(__file__).resolve().parents[1] / "docs" / "m1_8"
FLIPS = {
    "h1_gate/cpu16_s0/progs/h01_gravestone": {"hidden_part"},
    "h1_gate/cpu16_s0/progs/h07_anvil": {"hidden_part"},
    "h1_gate/cpu16_s0/progs/h24_bell_tower": {"duplicate_surface"},
    "pregate2/gate_s0/progs/02_horned_helmet": {"hidden_part"},
    "pregate2/gate_s0/progs/06_pillory_stocks": {"hidden_part"},
    "pregate2/gate_s0/progs/14_defence_turret": {"hidden_part"},
    "pregate2/gate_s0/progs/33_standing_torch": {"hidden_part", "duplicate_surface"},
    "pregate2/gate_s0/progs/34_candelabra": {"duplicate_surface"},
    "pregate2/gate_s0/progs/43_burger": {"hidden_part"},
}


@pytest.mark.parametrize("path", sorted(FLIPS))
def test_documented_v1_flip(path):
    prog = ir.load(ROOT / f"{path}.yaml")
    assert {f.code for f in hidden_failures(build(prog, CFG), CFG)} == FLIPS[path]
