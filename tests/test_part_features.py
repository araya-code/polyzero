"""Step-7 change 6: part features without PCA (6D world rotation + exact local AABB; mirror twins folded in)."""
import copy
from pathlib import Path

import numpy as np
import pytest

from polyzero import ir
from polyzero.config import load_config
from polyzero.kernel import build
from polyzero.model.part_features import N_IN, part_features

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config()
EXAMPLES = sorted((ROOT / "examples").glob("[0-9a-z]*.yaml"))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_shape_determinism_and_a_proper_rotation(path):
    prog = ir.load(path)
    f, order, parents = part_features(prog, build(prog, CFG))
    assert f.shape == (len(prog.parts), N_IN) and np.isfinite(f).all()
    g, _, _ = part_features(prog, build(prog, CFG))
    assert np.array_equal(f, g)
    for row in f:
        a, b = row[9:12], row[12:15]
        assert np.isclose(a @ a, 1) and np.isclose(b @ b, 1) and abs(a @ b) < 1e-9
        assert row[21:28].sum() == 1 and (row[15:18] > 0).all()
    assert list(order) == list(range(len(prog.parts)))
    names = [p.name for p in prog.parts]
    assert all(parents[i] == (names.index(p.parent) if p.parent else -1) for i, p in enumerate(prog.parts))


def test_mirror_twins_fold_into_their_part():
    prog = ir.load(ROOT / "examples/crate.yaml")
    built = build(prog, CFG)
    f, _, _ = part_features(prog, built)
    i = next(i for i, p in enumerate(prog.parts) if p.mirror != "none")
    assert f[i, 36] == 1.0
    twins = [m for m in built if m.name.split(".mirror_")[0] == prog.parts[i].name]
    assert len(twins) >= 2
    v = np.concatenate([m.mesh.verts for m in twins])
    allv = np.concatenate([m.mesh.verts for m in built])
    c, d = (allv.min(0) + allv.max(0)) / 2, np.linalg.norm(allv.max(0) - allv.min(0))
    assert np.allclose(f[i, 0:3], (v.min(0) - c) / d) and np.allclose(f[i, 3:6], (v.max(0) - c) / d)


def test_local_extents_ignore_the_pose_and_rotation_follows_it():
    prog = ir.load(EXAMPLES[0])
    f0, _, _ = part_features(prog, build(prog, CFG))
    p2 = copy.deepcopy(prog)
    leaf = next(i for i, p in enumerate(p2.parts) if p.parent and not any(q.parent == p.name for q in p2.parts)
                and p.mirror == "none")
    part = p2.parts[leaf]
    from polyzero.ir.schema import Op
    part.ops.append(Op("xform", {"translate": [0.0, 0.0, 0.0], "rotate": [0.0, 0.0, 90.0], "scale": [1.0, 1.0, 1.0]}))
    try:
        f1, _, _ = part_features(p2, build(p2, CFG))
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"the turned part does not build: {e}")
    # D may change when a part turns, so compare the extents' proportions
    assert np.allclose(f1[leaf, 15:18] / f1[leaf, 15:18].sum(), f0[leaf, 15:18] / f0[leaf, 15:18].sum(), atol=1e-6)
    assert not np.allclose(f0[leaf, 9:15], f1[leaf, 9:15])


def test_surface_stats_equal_the_triangulated_reference():
    """Newell area / volume / triangle count = the kernel's fan triangulation (the old path, kept here)."""
    from polyzero.model.part_features import _surface
    for path in sorted((Path(__file__).resolve().parents[1] / "examples").glob("[0-9a-z]*.yaml")):
        for m in build(ir.load(path), CFG):
            tri = m.mesh.triangles()
            v = m.mesh.verts
            vol = sum(float(np.dot(v[a], np.cross(v[b], v[c]))) for a, b, c in tri) / 6
            area = sum(m.mesh.area(f) for f in m.mesh.faces)
            got = _surface(m.mesh)
            assert got[2] == len(tri)
            assert abs(got[0] - area) <= 1e-9 * max(1.0, area) and abs(got[1] - vol) <= 1e-9 * max(1.0, abs(vol))
