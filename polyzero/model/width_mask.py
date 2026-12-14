"""actions_v1 width-fit mask (D52 O1 + amendment, advisor 14 Dec evening): which length bins an inset width / bevel
width / extrude inset may take, given w_max of the (mesh, selection) it applies to (kernel.width_fit.op_wmax).
ONE function set, imported by the dataset builder, the training loss (masked log-softmax), the decoder and the STOP C
harness, so training = decoding.

Length bins (actions.DEFAULTS): `length_bins` log bins over `length_range` x D. Bin k decodes
exp(lo + k step + r) with the residual r CLIPPED to [-step/2, +step/2] (every bin, the edge bins too), rounded to the
IR's 4 decimals. So bin k's decodable widths are [bottom4(k), top4(k)] and the decodable range is
[bottom4(0), top4(n-1)] = [~0.00045 D, ~0.56 D].
Rule B (adopted): cap = floor4(w_max); bin k is legal iff cap >= 1e-4 and bottom4(k) <= cap; a decoded width is
min(decoded, cap). Exact at the (bin, residual) level and non-restrictive: every real NF width <= w_max is a 4-dp number
<= cap, so its bin stays legal and decodes back to itself (check_real).
Rule A (largest decodable width <= w_max) was rejected: it masked 371 real chest bevel tokens (APPROACHES).
No legal bin (w_max None: empty selection / width-independent failure; or cap < 1e-4): the caller must mask the op
kind or selection upstream (`op_legal` False); `legal_bins` never returns an all-False row to a softmax silently:
`require_legal` raises.
The extrude `inset` field: 0 (no inset) is always legal; a non-zero inset follows the same rule.
"""
import math

from .actions import DEFAULTS, Q

DECIMALS = 4
UNIT = 10.0 ** -DECIMALS


def floor4(w):
    return math.floor(w * 10 ** DECIMALS) / 10 ** DECIMALS


def grid(d, c=None):
    """(lo, step, n) of the length bins for scale D = d."""
    c = {**DEFAULTS, **(c or {})}
    n, (r0, r1) = c["length_bins"], c["length_range"]
    lo, hi = math.log(r0 * d), math.log(r1 * d)
    return lo, (hi - lo) / (n - 1), n


def clip_residual(d, r, c=None):
    _, step, _ = grid(d, c)
    return min(max(r, -step / 2), step / 2)


def _unlog(d, k, r, c=None):
    """The codec's own float expression (actions.Q.unlog), so the mask and decode agree to the last bit."""
    cc = {**DEFAULTS, **(c or {})}
    return Q(d, c).unlog(k, r, cc["length_bins"], cc["length_range"])


def decode_width(d, k, r, wmax=None, c=None):
    """The width bin k + residual r decodes to: residual clipped to the bin, rounded to 4 dp, capped (rule B).
    = actions.decode's width fields (Q.width_len), plus the cap."""
    w = round(_unlog(d, k, clip_residual(d, r, c), c), DECIMALS)
    return w if wmax is None else min(w, floor4(wmax))


def bottom4(d, k, c=None):
    return round(_unlog(d, k, -grid(d, c)[1] / 2, c), DECIMALS)


def top4(d, k, c=None):
    return round(_unlog(d, k, grid(d, c)[1] / 2, c), DECIMALS)


def top_width(d, c=None):
    """The largest decodable width (the bevel planarity check's range, width_fit.op_wmax w_top)."""
    return top4(d, grid(d, c)[2] - 1, c)


def edges(d, c=None):
    """Every bin's bottom / centre / top width (probe and planarity sample widths)."""
    _, step, n = grid(d, c)
    return sorted({round(_unlog(d, k, off, c), DECIMALS) for k in range(n) for off in (-step / 2, 0, step / 2)})


def op_legal(wmax):
    return wmax is not None and floor4(wmax) >= UNIT


def legal_bins(d, wmax, c=None):
    """[bool] per length bin (rule B). All False when the op itself is illegal (see op_legal)."""
    n = grid(d, c)[2]
    if not op_legal(wmax):
        return [False] * n
    cap = floor4(wmax)
    return [bottom4(d, k, c) <= cap for k in range(n)]


def require_legal(d, wmax, c=None):
    """legal_bins, or ValueError when no bin is legal (never feed an all -inf row to a softmax)."""
    row = legal_bins(d, wmax, c)
    if not any(row):
        raise ValueError(f"no legal width bin (w_max {wmax}): mask the op kind / selection upstream")
    return row


def legal_rule_a(d, wmax, c=None):
    """Rejected rule A, kept for the record and the comparison test only."""
    n = grid(d, c)[2]
    return [wmax is not None and top4(d, k, c) <= wmax for k in range(n)]


def check_real(d, wmax, width, c=None):
    """Dataset-build assert for a real (NF) width: its bin is legal and decode(encode(width)) == width.
    Returns (bin, residual). Raises ValueError otherwise (the record is excluded and counted, never stored)."""
    cc = {**DEFAULTS, **(c or {})}
    k, r = Q(d, c).log(width, cc["length_bins"], cc["length_range"])  # the codec's own encoder
    if not legal_bins(d, wmax, c)[k]:
        raise ValueError(f"real width {width} in a masked bin {k} (w_max {wmax})")
    back = decode_width(d, k, r, wmax, c)
    if back != width:
        raise ValueError(f"real width {width} decodes to {back} (bin {k}, residual {r:.4f}, w_max {wmax})")
    return k, r


def inset_field_legal(d, wmax, c=None):
    """The extrude inset field: (no-inset always legal, [bool] per length bin for a non-zero inset)."""
    return True, legal_bins(d, wmax, c)


def max_residual(d, k, wmax, c=None):
    """The residual that makes bin k decode to the cap floor4(w_max) (rule B), in the codec's own float expression;
    decode clips it to the bin ([-step/2, +step/2]). For a legal bin, decode(k, max_residual) <= cap."""
    cc = {**DEFAULTS, **(c or {})}
    n, (r0, r1) = cc["length_bins"], cc["length_range"]
    lo, hi = math.log(r0 * d), math.log(r1 * d)
    return math.log(floor4(wmax)) - (lo + k * (hi - lo) / (n - 1))
