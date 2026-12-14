"""Stage manifest, pipeline contract v1 (M2 plan step 9; advisor 14 Dec: APPROVE WITH CHANGES, applied). A JSON file
beside every exported .glb, so the next stage (texture, animation, an engine adapter) knows what it got without
reading the program or our config. Any change to the field set bumps MANIFEST_VERSION.

`<name>.glb` -> `<name>.stage.json`, built in Python from the kernel on the CANONICAL program (exactly what Blender
gets: compile_program passes the same Program to both), never read back from the .glb:
  manifest_version, stage "mesh", object, polyir_version, program_hash (ir.canonical_hash), glb_sha256, units "m",
  axes        PolyIR is +Z up, -Y front. The glb is Blender's glTF default (export_yup): PolyIR (x, y, z) -> glTF
              (x, z, -y), so the front faces glTF +Z.
  budget      {tier, tris: [lo, hi], max_parts} from cfg budget_tiers;
  palette     per slot: index, sRGB hex, the glb material name "pz_<slot>_<HEX>" (compile.py material());
  tris        total triangles (same count as the Judge's tri gate);
  nodes       kernel build order (depth, then name; parents first), one per exported object:
      name, source (the PolyIR part; mirror copies are "<source>.mirror_<axes>"), reflected (axes of the copy, [] for
      originals; inherited from mirrored parents too), part_mirror (the source part's own mirror flag), parent,
      role (null in v1: reserved; the vocabulary will be the codec's closed role set, brain.py ROLES, validated once
      generators exist), pivot + frame (WORLD space, PolyIR axes; a copy's frame is a proper rotation m F m while its
      mesh is reflected with flipped winding; glTF nodes instead carry Y-up transforms relative to their parent),
      pivot_glb (the world pivot in glTF axes), palette_slot, material_slot (reserved, 0 in PolyIR 1), tris.
Deterministic: sorted keys, floats rounded to 1e-6 (-0 normalised), no paths or times.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from .. import ir
from ..kernel import build

MANIFEST_VERSION = 1
SUFFIX = ".stage.json"
MIRROR_TAG = ".mirror_"


def _r(x):
    return [round(float(v), 6) + 0.0 for v in np.asarray(x).ravel()]


def _tris(mesh):
    return int(sum(len(f) - 2 for f in mesh.faces))


def to_glb(p):
    """PolyIR (x, y, z) -> glTF Y-up (x, z, -y)."""
    x, y, z = p
    return [x + 0.0, z + 0.0, -y + 0.0]


def canonical_program(program, cfg):
    """The Program Blender gets: ir.canonical (defaults filled, palette upper-cased, parts sorted)."""
    if not isinstance(program, ir.Program):
        program = ir.load(program)
    return ir.from_dict(ir.canonical(program, cfg))


def manifest(program, cfg, glb=None, roles=None):
    """program: an ir.Program or a path (canonicalised here); glb: the exported file (hashed if given);
    roles: {part name: role} (v1: None everywhere unless given)."""
    program = canonical_program(program, cfg)
    parts = build(program, cfg)
    src = {p.name: p for p in program.parts}
    roles = roles or {}
    nodes = []
    for pm in parts:
        base, _, axes = pm.name.partition(MIRROR_TAG)
        reflected = sorted(axes.split(MIRROR_TAG)) if axes else []
        sp = src[base]
        pivot = _r(pm.frame[:3, 3])
        nodes.append({"name": pm.name, "source": base, "reflected": reflected, "part_mirror": sp.mirror,
                      "parent": pm.parent, "role": roles.get(base), "pivot": pivot, "pivot_glb": to_glb(pivot),
                      "frame": _r(pm.frame), "palette_slot": pm.color, "material_slot": sp.material_slot,
                      "tris": _tris(pm.mesh)})
    tier = cfg["budget_tiers"][program.budget]
    return {"manifest_version": MANIFEST_VERSION, "stage": "mesh", "object": program.object,
            "polyir_version": program.polyir_version,
            "budget": {"tier": program.budget, "tris": list(tier["tris"]), "max_parts": tier["max_parts"]},
            "program_hash": ir.canonical_hash(program, cfg),
            "glb_sha256": hashlib.sha256(Path(glb).read_bytes()).hexdigest() if glb else None,
            "units": "m", "axes": {"polyir": {"up": "+Z", "front": "-Y"},
                                   "glb": {"up": "+Y", "front": "+Z", "from_polyir": "(x, y, z) -> (x, z, -y)"}},
            "palette": [{"slot": i, "colour": c, "glb_material": f"pz_{i}_{c[1:]}"}
                        for i, c in enumerate(program.palette)],
            "tris": sum(n["tris"] for n in nodes), "nodes": nodes}


def path_for(glb):
    glb = Path(glb)
    return glb.with_name(glb.stem + SUFFIX)


def write(program, cfg, glb, roles=None):
    """Write the manifest beside `glb` (atomic: temp file + rename). Returns its path."""
    m = manifest(program, cfg, glb, roles)
    dest = path_for(glb)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_text(json.dumps(m, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return dest
