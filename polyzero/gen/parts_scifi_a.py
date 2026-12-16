"""Helpers shared by the scifi-A kinds (hover_car, starfighter, cargo_freighter, mech_walker, hover_bike,
planetary_rover). Built only on grammar.py. No set iteration, no global randomness.

Placement conventions used by every scifi-A kind (forward = -Y, Z up, origin at the base centre):
  * every part gets a WORLD pose (`world=`); the grammar converts it to the parent's rounded frame;
  * a part that uses mirror ops carries its whole placement in `pre` (the world matrix of its first copy) and gets
    `world=np.eye(4)`: the grammar then writes the inverse of its parent's frame as its pose, so the mirror plane
    (applied before the pose) is the world x = 0 plane whatever the parent's frame is;
  * a pair that has children is built with the part-level mirror (`part_mirror="x"`): the whole subtree is reflected.
"""
import numpy as np

from .grammar import (GenError, R, T, chance, draw, draw_int, fit_budget, jitter_colour, snap)
from ..ir.schema import IRError
from ..kernel.mesh import KernelError

__all__ = ["cuts", "bevel", "jitter_all", "run_sampler", "ROBUST_ERRORS", "decorrelate"]

ROBUST_ERRORS = (GenError, IRError, KernelError)


def cuts(m, axis="z", lo=0.0, hi=1.0):
    """m loopcuts evenly between lo and hi (fractions of the bounding box along `axis`)."""
    return [("loopcut", {"axis": axis, "position": round(lo + (hi - lo) * (j + 1) / (m + 1), 4)}) for j in range(m)]


def bevel(width, segments=1, edges="all"):
    return ("bevel", {"edges": edges, "width": round(float(width), 4), "segments": int(segments)})


def jitter_all(rng, preset, base, amount=0.1):
    """Palette dict with a per-colour jitter (none for `plain`)."""
    return {k: jitter_colour(rng, v, 0.0 if preset == "plain" else amount) for k, v in base.items()}


def decorrelate(rng, preset):
    """`hard` and `varied` share the draws of a seed; hard skips a few so its programs differ from varied's."""
    if preset == "hard":
        rng.random(5)


def run_sampler(params, blueprint, budget, levels, start, cfg=None, tries=5):
    """Draw parameters from the rng, build with the level-of-detail search; on a grammar/kernel miss (contact or flush
    assert, a degenerate op) redraw (the rng moves on, so the result stays a function of the seed).
    params(attempt) -> dict; blueprint(p, budget, level_dict) -> Blueprint. Returns (Program, Blueprint)."""
    last = None
    for attempt in range(tries):
        p = params(attempt)
        try:
            prog, _, bp, _ = fit_budget(lambda lv: blueprint(p, budget, lv), budget, levels, start, cfg)
            return prog, bp
        except ROBUST_ERRORS as e:  # noqa: PERF203 - a yield miss on one draw is a redraw, not a failure
            last = e
    raise last
