"""actions_v1 width-fit mask (D52 O1): which length bins an inset width / bevel width / extrude inset may take, given
w_max of the (mesh, selection) it applies to (kernel.width_fit.op_wmax). The same function serves the decoder, the
STOP C harness and training (masked log-softmax), so training = decoding.

Length bins (actions.DEFAULTS): `length_bins` log bins over `length_range` x D; bin k decodes
exp(lo + k step + residual), rounded to the IR's 4 decimals. Rules:
  "B" (default): bin k is legal iff its smallest decodable width round(exp(lo + k step - step/2), 4) <= w_max; the
      decoded width is capped at floor4(w_max) (`cap`), so no decoded width is ever above w_max.
  "A" (advisor review change 3 as first written): bin k is legal iff its largest decodable width
      round(exp(lo + k step + step/2), 4) <= w_max (no cap needed). Masks real tokens (docs/m2/o1/o1_measure.md).
w_max None (empty selection or a width-independent prep failure) -> no bin is legal: the op fails at every width.
"""
import math

from .actions import DEFAULTS

DECIMALS = 4


def floor4(w):
    return math.floor(w * 10 ** DECIMALS) / 10 ** DECIMALS


def _grid(d, c=None):
    c = {**DEFAULTS, **(c or {})}
    n, (r0, r1) = c["length_bins"], c["length_range"]
    lo, hi = math.log(r0 * d), math.log(r1 * d)
    return lo, (hi - lo) / (n - 1), n


def legal_bins(d, wmax, rule="B", c=None):
    """[bool] per length bin, for a program of scale D = d."""
    lo, step, n = _grid(d, c)
    if wmax is None:
        return [False] * n
    off = -step / 2 if rule == "B" else step / 2
    return [round(math.exp(lo + k * step + off), DECIMALS) <= wmax for k in range(n)]


def cap(width, wmax):
    """The decoded width under rule B: never above floor4(w_max)."""
    return min(width, floor4(wmax))


def max_residual(d, k, wmax, c=None):
    """Largest log-residual bin k may carry under the rule-B cap (the residual head's upper bound at this op)."""
    lo, step, _ = _grid(d, c)
    top = floor4(wmax)
    return math.log(top) - (lo + k * step) if top > 0 else -math.inf
