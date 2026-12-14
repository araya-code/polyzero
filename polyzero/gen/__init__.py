"""Procedural program generators (M2 step 4): grammar.py (blueprints -> relaxed-normal-form PolyIR) and kinds/."""
import numpy as np

from .grammar import PRESETS, GenError


def registry():
    from .kinds import KINDS
    return KINDS


def generate(kind, budget, preset, seed, cfg=None):
    """One program: the kind's sampler on numpy.random.default_rng(seed). Same seed -> same program."""
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {PRESETS}")
    rng = np.random.default_rng(int(seed))
    return registry()[kind].sample(rng, budget, preset, cfg)


__all__ = ["GenError", "PRESETS", "generate", "registry"]
