"""Speed-backlog A/B (M2, 14 Dec): vectorised Mesh.finalize face check vs the original, by monkeypatch; the kernel is NOT changed.
Run: PYTHONPATH=<repo> PYTHONHASHSEED=0 OMP_NUM_THREADS=1 python scripts/finalize_ab.py"""
import itertools, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from polyzero import ir
from polyzero.config import load_config
from polyzero.kernel import build, mesh as M
from polyzero.kernel.mesh import Mesh, EPS, _cross, edge, fan, KernelError
from nano_spike_v1 import perturbed

ORIG = Mesh.finalize

def flat_convex(verts, faces, tol):
    """bool per face, same rule as Mesh.is_flat_and_convex (triangles: True)."""
    ok = np.ones(len(faces), dtype=bool)
    by_k = {}
    for i, f in enumerate(faces):
        if len(f) > 3:
            by_k.setdefault(len(f), []).append(i)
    for k, idx in by_k.items():
        P = verts[np.array([faces[i] for i in idx])]             # (n, k, 3)
        nrm = _cross(P, np.roll(P, -1, axis=1)).sum(axis=1)       # newell
        length = np.sqrt((nrm * nrm).sum(axis=1))
        good = length >= EPS
        nrm = nrm / np.where(good, length, 1.0)[:, None]
        dev = np.abs(((P - P.mean(axis=1, keepdims=True)) * nrm[:, None, :]).sum(axis=2)).max(axis=1)
        a = np.roll(P, -1, axis=1) - P
        b = np.roll(P, 1, axis=1) - P
        c = _cross(a, b)
        ang = np.degrees(np.arctan2(np.sqrt((c * c).sum(axis=2)), (a * b).sum(axis=2)))
        ang = np.where((c * nrm[:, None, :]).sum(axis=2) < -EPS, 360 - ang, ang)
        ok[idx] = good & (dev <= tol) & (ang.max(axis=1) < 180 - 1e-6)
    return ok

def fast_finalize(self, tol):
    for face in self.faces:
        if len(set(face)) != len(face) or len(face) < 3:
            raise KernelError("degenerate", "face repeats a vertex")
    mask = flat_convex(self.verts, self.faces, tol)
    faces = []
    for face, ok in zip(self.faces, mask):
        if ok:
            faces.append(face)
        else:
            faces += [tuple(face[i] for i in t) for t in fan(self.points(face))]
    used = sorted({i for f in faces for i in f})
    new = {old: i for i, old in enumerate(used)}
    seams = {edge(new[a], new[b]) for a, b in self.seams if a in new and b in new}
    out = Mesh(self.verts[used], [tuple(new[i] for i in f) for f in faces], seams)
    out.seams &= set(out.edge_faces())
    return out

def digests(prog, cfg):
    parts = build(prog, cfg)
    return [(p.name, p.mesh.digest(), tuple(sorted(p.mesh.seams))) for p in parts]

cfg = load_config()
progs = []
for f in sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.yaml")):
    p = ir.load(f); progs.append((f.stem, p))
    c = itertools.count(1)
    for _ in range(40):
        try: progs.append((f.stem + "~", perturbed(p, False, next(c))))
        except Exception: pass
for f in sorted((Path(__file__).resolve().parents[1] / "targets" / "m1v2").glob("[0-9]*.yaml")):
    progs.append((f.stem, ir.load(f)))
print("programs", len(progs))
mism = 0; errs = 0; t = {"orig": 0.0, "fast": 0.0}
for name, p in progs:
    res = {}
    for tag, fn in (("orig", ORIG), ("fast", fast_finalize)):
        Mesh.finalize = fn
        t0 = time.perf_counter()
        try: res[tag] = digests(p, cfg)
        except KernelError as e: res[tag] = ("err", e.code)
        t[tag] += time.perf_counter() - t0
    if res["orig"] != res["fast"]:
        mism += 1; print("MISMATCH", name)
Mesh.finalize = ORIG
print("mismatches", mism, "time orig %.2fs fast %.2fs" % (t["orig"], t["fast"]))
