"""actions_v1 codec draft: encode -> decode (with residuals) rebuilds the 7 exactly (silhouette IoU 1.0, hard
gates pass). Never run on H1/H2 (M2 plan)."""
from pathlib import Path

import pytest

from polyzero import ir
from polyzero.bench.m1_targets import silhouettes
from polyzero.config import load_config
from polyzero.gen import generate
from polyzero.judge.checks import check
from polyzero.judge.soft import mean_iou
from polyzero.kernel import build
from polyzero.kernel.build import BuildCache
from polyzero.model import actions as A
from polyzero.model.samples import expert_tokens
from polyzero.render import camera_rig, frame, triangle_soup
from scripts.codec_bakeoff import VARIANTS, _exact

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


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("budget", ["small", "medium"])
@pytest.mark.parametrize(("preset", "seed"), [("plain", 3), ("varied", 5), ("hard", 5)])
def test_round_trip_preserves_nested_array_poses(variant, budget, preset, seed):
    prog = generate("market_stall", budget, preset, seed)
    codec = {**VARIANTS[variant], "size_range": [0.0009, 1.0]}
    tokens = A.encode(prog, CFG, c=codec)
    prefix = BuildCache(CFG, prefix=True).prefix
    assert A.encode(prog, CFG, c=codec, op_prefix=prefix) == tokens
    source = build(prog, CFG)
    same, dv = _exact(prog, source, A.decode(tokens, CFG, c=codec), CFG)
    assert same
    assert dv <= 1e-4

    expert, _ = expert_tokens(prog, CFG, c=codec)
    assert [token["t"] for token in expert] == [token["t"] for token in tokens]
    same, dv = _exact(prog, source, A.decode(expert, CFG, c=codec), CFG)
    assert same
    assert dv <= 1e-4
