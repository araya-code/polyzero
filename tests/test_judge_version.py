"""Judge v1 freeze mechanics (D48(1)): judge.version names one exact judge; a change to polyzero/judge/*.py or to
the judge / hidden config sections must bump judge.version and this pin (and is a new judge: rescore, never mix)."""
import hashlib
import json
from pathlib import Path

from helpers import CFG

PINS = {1: "f279d927fb1102b34a3a3bd75d6e491dbb849617bc2bbf4ae3a26c49e253a34d"}


def judge_sha(cfg):
    root = Path(__file__).resolve().parents[1] / "polyzero" / "judge"
    h = hashlib.sha256()
    for f in sorted(root.glob("*.py")):
        h.update(f.name.encode() + b"\0" + f.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    h.update(json.dumps({"judge": cfg["judge"], "hidden": cfg["hidden"]}, sort_keys=True).encode())
    return h.hexdigest()


def test_judge_version_pins_the_code_and_config():
    version = CFG["judge"]["version"]
    assert version in PINS, f"judge.version {version} has no pin"
    assert judge_sha(CFG) == PINS[version], f"polyzero/judge or its config changed: bump judge.version and the pin ({judge_sha(CFG)})"
