"""Frozen actions_v1 part roles from generator blueprints."""
import numpy as np

from ..gen import PRESETS, registry
from . import fields as F


def part_roles(program, blueprint):
    """Map original part names to exact vocabulary matches."""
    roles = {part.name: part.role for part in blueprint.parts}
    assert roles.keys() == {part.name for part in program.parts}, "blueprint and program part names differ"
    vocab = set(F.table()["roles"])
    return {name: role if role in vocab else "other" for name, role in roles.items()}


def regenerate(kind, budget, preset, seed, cfg=None):
    """Regenerate a dataset row's program and its blueprint with a single sampler call."""
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {PRESETS}")
    rng = np.random.default_rng(int(seed))
    return registry()[kind].blueprint(rng, budget, preset, cfg)


def decoded_roles(tokens, parts):
    """Carry PART roles over the decoder's renaming, in its emitted order."""
    return {part.name: tok["role"] for part, tok in
            zip(parts, (tok for tok in tokens if tok["t"] == "PART"), strict=True)}
