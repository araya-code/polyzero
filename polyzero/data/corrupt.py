"""Deterministic PolyIR mutations for the dataset's negative canaries."""
from collections import Counter
from copy import deepcopy

import numpy as np

from polyzero.ir import Op, Program
from polyzero.kernel import build


class NotApplicable(ValueError):
    """The mutation cannot be expressed on this program within the PolyIR limits."""


def _can_transform(part, cfg):
    return len(part.ops) < cfg["limits"]["max_ops_per_part"]


def _transform(part, offset, scale=1.0):
    part.ops.append(Op("xform", {"translate": offset.tolist(), "scale": [scale] * 3}))


def float_part(program, cfg) -> Program:
    """Target floating_part by lifting a leaf by twice the model diagonal."""
    parents = {p.parent for p in program.parts}
    leaves = [p for p in program.parts if p.name not in parents and _can_transform(p, cfg)]
    if len(program.parts) < 2 or not leaves:
        raise NotApplicable("need a movable leaf and a second part")
    out = deepcopy(program)
    built = {p.name: p for p in build(program, cfg)}
    verts = np.vstack([p.mesh.verts for p in built.values()])
    leaf = max(sorted(leaves, key=lambda p: p.name), key=lambda p: built[p.name].mesh.verts[:, 2].min())
    rise = np.array([0.0, 0.0, 2 * np.linalg.norm(np.ptp(verts, axis=0))])
    if leaf.parent is not None:
        rise = built[leaf.parent].frame[:3, :3].T @ rise
    _transform(next(p for p in out.parts if p.name == leaf.name), rise)
    return out


def duplicate_part(program, cfg) -> Program:
    """Target duplicate_surface by copying a part at its exact pose."""
    built = build(program, cfg)
    copies = Counter(p.name.split(".")[0] for p in built)
    spare = cfg["budget_tiers"][program.budget]["max_parts"] - len(built)
    by_name = {p.name: p for p in built}
    eligible = [p for p in program.parts if copies[p.name] <= spare]
    if not eligible:
        raise NotApplicable("no room for a duplicate within the PolyIR part limit")
    source = min(eligible, key=lambda p: (len(by_name[p.name].mesh.faces), p.name))
    out = deepcopy(program)
    for i in range(len(program.parts) + 1):
        name = f"canary_copy{i}"
        if name not in copies and len(name) <= cfg["limits"]["name_max_len"]:
            duplicate = deepcopy(source)
            duplicate.name = name
            out.parts.append(duplicate)
            return out
    raise NotApplicable("no available name for the duplicate")


def lift_model(program, cfg) -> Program:
    """Target not_grounded by translating every root up by the same amount."""
    out = deepcopy(program)
    roots = [p for p in out.parts if p.parent is None]
    if not roots or not all(_can_transform(p, cfg) for p in roots):
        raise NotApplicable("need room to translate every root")
    rise = np.array([0.0, 0.0, 3 * cfg["size_bounds"]["ground_tol_m"] + cfg["weld_distance_m"]])
    for root in roots:
        _transform(root, rise)
    return out


def oversize_model(program, cfg) -> Program:
    """Target size_out_of_bounds by scaling the model about its ground plane."""
    if not program.parts or not all(_can_transform(p, cfg) for p in program.parts):
        raise NotApplicable("need room to scale every part")
    out = deepcopy(program)
    built = {p.name: p for p in build(program, cfg)}
    verts = np.vstack([p.mesh.verts for p in built.values()])
    scale = float(1.1 * cfg["size_bounds"]["max_extent_m"] / np.ptp(verts, axis=0).max())
    if scale <= 1.0:
        raise NotApplicable("the program is already too large")
    ground_shift = np.array([0.0, 0.0, (1.0 - scale) * verts[:, 2].min()])
    parents = {p.name: p.parent for p in program.parts}
    for part in out.parts:
        offset = ground_shift
        if part.parent is not None:
            frame = built[part.parent].frame
            grandparent = parents[part.parent]
            origin = built[grandparent].frame[:3, 3] if grandparent is not None else np.zeros(3)
            # A part inherits its parent's rotation and translation, but never its scale.
            # Scale the parent's local pivot displacement here to fill in the missing scale.
            offset = (scale - 1) * (frame[:3, :3].T @ (frame[:3, 3] - origin))
        _transform(part, offset, scale)
    return out


CORRUPTIONS = {
    "float_part": float_part,
    "duplicate_part": duplicate_part,
    "lift_model": lift_model,
    "oversize_model": oversize_model,
}
