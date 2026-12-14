"""FROZEN copy of polyzero.kernel.mesh.Mesh.finalize as at wip/m2 3c4cd34 (= tag m1.8): the scalar per-face
check. D48(2): the byte-identity oracle for the vectorised face mask. Never edit."""
from polyzero.kernel.mesh import KernelError, Mesh, edge, fan


def finalize_old(mesh, tol):
    faces = []
    for face in mesh.faces:
        if len(set(face)) != len(face) or len(face) < 3:
            raise KernelError("degenerate", "face repeats a vertex")
        if len(face) == 3 or mesh.is_flat_and_convex(face, tol):
            faces.append(face)
        else:
            faces += [tuple(face[i] for i in t) for t in fan(mesh.points(face))]
    used = sorted({i for f in faces for i in f})
    new = {old: i for i, old in enumerate(used)}
    seams = {edge(new[a], new[b]) for a, b in mesh.seams if a in new and b in new}
    out = Mesh(mesh.verts[used], [tuple(new[i] for i in f) for f in faces], seams)
    out.seams &= set(out.edge_faces())
    return out
