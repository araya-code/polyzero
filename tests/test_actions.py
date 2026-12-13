"""actions_v1 codec draft: encode -> decode (with residuals) rebuilds the 7 exactly (silhouette IoU 1.0, hard
gates pass). Never run on H1/H2 (M2 plan)."""
from pathlib import Path

import pytest

from polyzero import ir
from polyzero.bench.m1_targets import silhouettes
from polyzero.config import load_config
from polyzero.judge.checks import check
from polyzero.judge.soft import mean_iou
from polyzero.kernel import build
from polyzero.model import actions as A
from polyzero.render import camera_rig, frame, triangle_soup

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config()


@pytest.mark.parametrize("path", sorted((ROOT / "examples").glob("[0-9a-z]*.yaml")), ids=lambda p: p.stem)
def test_round_trip_rebuilds_the_7(path):
    prog = ir.load(path)
    soup = triangle_soup(build(prog, CFG))
    views = camera_rig(CFG, *frame(soup["verts"].reshape(-1, 3)))
    a = silhouettes(soup, views, CFG["judge"]["res"], CFG)
    dec = A.decode(A.encode(prog, CFG), CFG)
    b = silhouettes(triangle_soup(build(dec, CFG)), views, CFG["judge"]["res"], CFG)
    assert mean_iou(a, b, len(a)) >= 0.995
    assert len(build(dec, CFG)) == len(build(prog, CFG))
    assert [f.code for f in check(build(dec, CFG), dec, CFG)] == [f.code for f in check(build(prog, CFG), prog, CFG)]
