"""R7/R9 (step-7 review change 16): the step-7 trainers, evaluators and data scripts read only manifest paths,
examples/ and (STOP D) targets/m1v2; a held-out path (targets/h1, targets/h2) appears only in a refusal."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ["train_step7.py", "train_value_step7.py", "eval_step7.py", "stop_d.py", "precompute_step7.py",
           "value_precompute_step7.py", "value_labels.py", "canary_check.py", "r6_gate.py", "shakedown_step7.py",
           "identity_9v.py", "d55_value_weight.py", "ops/rehearse_step7.py", "check_manifest.py", "ops/real_step7.py"]


def test_step7_scripts_never_open_held_out_targets():
    for name in SCRIPTS:
        for n, line in enumerate((ROOT / "scripts" / name).read_text().splitlines(), 1):
            if re.search(r"targets/h[12]|bench\.heldout", line):
                ctx = line + " " + (ROOT / "scripts" / name).read_text().splitlines()[n] if n else line
                assert "refus" in ctx or "Never" in line or "never" in line, (name, n, line)


def test_step7_splits_refuse_held_out_and_test_for_training():
    pre = (ROOT / "scripts/precompute_step7.py").read_text()
    assert 'if "held_out" in splits' in pre
    lab = (ROOT / "scripts/value_labels.py").read_text()
    assert 'splits - {"train", "val_a"}' in lab
    for name in ("train_step7.py", "train_value_step7.py"):
        src = (ROOT / "scripts" / name).read_text()
        assert '"test"' not in src and "val_b" not in src.replace("val-B", ""), name
