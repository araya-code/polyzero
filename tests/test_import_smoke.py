"""M2 step 9: engine import smoke test (Blender part, report-only)."""
import copy
import sys
from pathlib import Path

from helpers import CFG, needs_blender

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import import_smoke  # noqa: E402


def _sample():
    manifest = {"tris": 30, "nodes": [
        {"name": "body", "parent": None, "pivot": [0.0, 0.0, 0.0]},
        {"name": "lid", "parent": "body", "pivot": [2.0, 1.0, 0.5]},
    ]}
    got = {"tris": 30,
           "nodes": {"body": {"parent": None, "pivot": [0.0, 0.0, 0.0]},
                     "lid": {"parent": "body", "pivot": [2.0, 1.0, 0.5]}},
           "bbox": [[-0.5, -0.5, 0.0], [2.5, 1.5, 1.5]]}
    bbox = [[-0.5, -0.5, 0.0], [2.5, 1.5, 1.5]]
    return manifest, got, bbox


def test_compare_accepts_matching_import():
    manifest, got, bbox = _sample()
    assert import_smoke.compare(manifest, got, bbox) is None


def test_compare_fails_on_swapped_axis():
    manifest, got, bbox = _sample()
    got = copy.deepcopy(got)
    got["nodes"]["lid"]["pivot"] = [2.0, 0.5, 1.0]  # Y and Z swapped
    assert import_smoke.compare(manifest, got, bbox) is not None
    manifest, got, bbox = _sample()
    got = copy.deepcopy(got)
    got["bbox"] = [[-0.5, 0.0, -0.5], [2.5, 1.5, 1.5]]  # bbox axes swapped
    assert import_smoke.compare(manifest, got, bbox) is not None


def test_compare_fails_on_wrong_parent():
    manifest, got, bbox = _sample()
    got = copy.deepcopy(got)
    got["nodes"]["lid"]["parent"] = None
    assert import_smoke.compare(manifest, got, bbox) is not None
    manifest, got, bbox = _sample()
    got = copy.deepcopy(got)
    got["nodes"]["lid"]["parent"] = "other"
    assert import_smoke.compare(manifest, got, bbox) is not None


def test_compare_fails_on_triangle_count():
    manifest, got, bbox = _sample()
    got = copy.deepcopy(got)
    got["tris"] = 31
    assert import_smoke.compare(manifest, got, bbox) is not None


@needs_blender
def test_one_example_end_to_end():
    out_dir = ROOT / "out" / "import_smoke_test"
    specs = [{"name": "crate", "source": ROOT / "examples" / "crate.yaml"}]
    results = import_smoke.run_import_smoke(specs, out_dir, CFG)
    assert results == [("crate", None)]
    assert (out_dir / "crate.glb").exists() and (out_dir / "crate.stage.json").exists()
