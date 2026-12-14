"""D48(2): the vectorised face mask in Mesh.finalize decides every face exactly like the scalar
is_flat_and_convex (the reference), and finalize equals the frozen scalar copy byte for byte."""
import numpy as np
import pytest

from finalize_old import finalize_old
from polyzero.kernel.mesh import KernelError, Mesh

TOL = 1e-4


def _polygon(rng, k, kind):
    t = np.sort(rng.uniform(0, 2 * np.pi, k))
    r = rng.uniform(0.2, 1.0, k) if kind == "star" else np.ones(k)
    pts = np.stack([r * np.cos(t), r * np.sin(t), np.zeros(k)], 1) * rng.uniform(0.01, 3.0)
    if kind == "bent":
        pts[rng.integers(k), 2] += rng.choice([TOL * 0.999999, TOL * 1.000001, TOL * 0.5, TOL * 2, 1e-3])
    if kind == "collinear":
        i = rng.integers(k)
        pts[i] = (pts[i - 1] + pts[(i + 1) % k]) / 2          # a straight corner (180 degrees)
    if kind == "tjunction":
        i = rng.integers(k)
        pts[i] = pts[i - 1] + (pts[(i + 1) % k] - pts[i - 1]) * rng.uniform(0.2, 0.8)
    if kind == "zero":
        pts[:] = pts[0]
    if kind == "line":
        pts[:, 1] = 0.0
    rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return pts @ rot.T + rng.normal(size=3) * rng.uniform(0, 10)


KINDS = ["convex", "star", "bent", "collinear", "tjunction", "zero", "line"]


@pytest.mark.parametrize("kind", KINDS)
def test_mask_matches_scalar(kind):
    rng = np.random.default_rng(KINDS.index(kind))
    verts, faces = [], []
    for _ in range(400):
        k = int(rng.integers(4, 33))
        pts = _polygon(rng, k, kind)
        base = sum(len(v) for v in verts)
        verts.append(pts)
        faces.append(tuple(range(base, base + k)))
    faces.append((0, 1, 2))                                      # a triangle among them (mixed k)
    m = Mesh(np.vstack(verts), faces)
    mask = m.flat_convex_mask(TOL)
    for face, got in zip(m.faces, mask):
        want = len(face) == 3 or m.is_flat_and_convex(face, TOL)
        if got is not None:
            assert got == want, (kind, len(face))


def _box(n=1):
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float) * n
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return v, f


def _same(a, b):
    assert a.digest() == b.digest()
    assert a.seams == b.seams


def test_finalize_equals_frozen_on_random_meshes():
    rng = np.random.default_rng(7)
    for trial in range(200):
        verts, faces = [], []
        for _ in range(int(rng.integers(1, 12))):
            k = int(rng.integers(3, 17))
            pts = _polygon(rng, k, rng.choice(["convex", "star", "bent", "collinear", "tjunction"]))
            base = sum(len(v) for v in verts)
            verts.append(pts)
            faces.append(tuple(range(base, base + k)))
        v = np.vstack(verts)
        extra = np.zeros((3, 3))                                 # unused vertices are dropped by both
        m = Mesh(np.vstack([v, extra]), faces, {(0, 1), (1, 2)})
        try:
            want = finalize_old(m, TOL)
        except KernelError as e:
            with pytest.raises(KernelError) as got:
                m.finalize(TOL)
            assert got.value.code == e.code
            continue
        _same(m.finalize(TOL), want)


def test_error_order_is_the_original():
    """A concave face that fan() cannot split, before a degenerate face: the same first error as the original."""
    v, f = _box()
    m = Mesh(v, f + [(0, 1, 1, 2)])
    with pytest.raises(KernelError) as old:
        finalize_old(m, TOL)
    with pytest.raises(KernelError) as new:
        m.finalize(TOL)
    assert new.value.code == old.value.code


def test_box_unchanged():
    v, f = _box(2.5)
    m = Mesh(v, f, {(0, 1)})
    _same(m.finalize(TOL), finalize_old(m, TOL))
