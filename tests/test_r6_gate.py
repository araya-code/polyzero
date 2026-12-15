import math

import pytest

from scripts.r6_gate import main, verdict


@pytest.mark.parametrize(("key", "boundary", "direction"), [
    ("nll", 2.0 * 1.01, math.inf),
    ("iou_seven", 0.8 - 0.005, -math.inf),
    ("iou_a512", 0.7 - 0.005, -math.inf),
])
def test_verdict_boundary(key, boundary, direction):
    inc = {"nll": 2.0, "iou_seven": 0.8, "iou_a512": 0.7}
    assert verdict(inc, {**inc, key: boundary}) == (True, [])

    ok, reasons = verdict(inc, {**inc, key: math.nextafter(boundary, direction)})
    assert not ok
    assert len(reasons) == 1
    assert key in reasons[0]


def test_verdict_skipped_metric():
    inc = {"nll": 2.0, "iou_seven": 0.8, "iou_a512": None}
    assert verdict(inc, inc.copy()) == (True, [])
    ok, reasons = verdict(inc, {**inc, "iou_seven": 0.79})
    assert not ok
    assert len(reasons) == 1
    assert "iou_seven" in reasons[0]


def test_verdict_missing_metric():
    inc = {"nll": 2.0, "iou_seven": 0.8, "iou_a512": 0.7}
    ok, reasons = verdict(inc, {**inc, "iou_a512": None})
    assert not ok
    assert len(reasons) == 1
    assert "iou_a512" in reasons[0]


@pytest.mark.parametrize("split", ["test", "val_b", "held_out"])
def test_cli_refuses_disallowed_split(split, tmp_path, capsys):
    out = tmp_path / "result.json"
    with pytest.raises(SystemExit) as error:
        main(["--incumbent", "A.pt", "--candidate", "B.pt", "--store", str(tmp_path / "store"),
              "--out", str(out), "--val-split", split])
    assert error.value.code == 2
    assert f"argument --val-split: invalid choice: '{split}'" in capsys.readouterr().err
    assert not out.exists()
