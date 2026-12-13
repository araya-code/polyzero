"""PolyBrain v0 skeleton (D34 §3.4; M2 plan steps 3-4). Sizes and heads are DRAFT until the Nano latency spike
(scripts/nano_spike.py) and STOP C fix them in default.yaml.

One leaf evaluation = one forward pass over
  part tokens    (<= max_parts; each built part encoded once and cached by its D30 digest: the per-leaf cost is the
                  encoder for the one changed part, timed separately by the spike),
  canvas tokens  (a tiny CNN over the low-res renders of the current state and their difference from the target,
                  views stacked as channels, downsampled to a canvas_grid x canvas_grid map = 64 tokens),
  cond tokens    (budget tier, view mask, text/image embedding: once per query),
  palette tokens (<= 8 target colours, an actions_v1 condition: once per query),
then a transformer trunk and light heads read from a summary token:
  policy (factored over the actions_v1 fields; 3-axis fields are 3 separate heads), residual (one per binned scalar),
  value (final Judge score), stop, blueprint (part-count class up to the Large tier, budget tier), and a pointer
  (parent part) over the part tokens plus a learned null/root slot. Token kinds keep spare slots (bones, rings: Track C).
"""
import torch
from torch import nn

from ..ir.ops import PRIM_TYPES
from .actions import DEFAULTS

PRESETS = {  # d_model, layers, heads; parameters ~ 12 x layers x d^2 in the trunk
    "nano5": (256, 6, 8),
    "nano10": (320, 8, 8),
    "nano15": (384, 8, 8),
}
STOP_C_PROPOSAL = {"size_bins": 128, "translate_fine_bins": 32}  # docs/M2_PLAN_DRAFT.md (codec draft measurements)
TOKEN_KINDS = 8  # summary/part/canvas/cond/palette + 3 spare (Track C bones, rings, ...)
OP_KINDS = 16    # detail ops of actions_v1 (bevel, inset, extrude, loopcut, taper, array, mirror_op, ...) + spare
ROLES = 64 + 1   # generator roles + "other"
PALETTE = 8
BLUEPRINT_PARTS = 96  # D06 Large max_parts


def fields(cfg):
    """{field: (axes, classes)} of the policy heads, from the actions_v1 draft numbers + the STOP C proposal."""
    a = dict(DEFAULTS, **STOP_C_PROPOSAL)
    lo, hi = cfg["limits"]["segments"]
    return {
        "token": (1, 12), "prim": (1, len(PRIM_TYPES)), "segments": (1, hi - lo + 1), "op": (1, OP_KINDS),
        "colour": (1, cfg["limits"]["palette_max"]), "role": (1, ROLES), "mirror": (1, 4),
        "rotate": (3, round(360 / a["rotate_step_deg"])), "translate_coarse": (3, a["translate_bins"]),
        "translate_fine": (3, a["translate_fine_bins"]), "size": (3, a["size_bins"]),
        "length": (1, a["length_bins"]), "unit": (1, a["unit_bins"]),
    }


RESIDUALS = 3 + 3 + 3 + 1 + 1  # translate, size, rotate, length, unit


class Canvas(nn.Module):
    """views x (RGB render + RGB difference) at res x res -> grid x grid tokens of width d."""

    def __init__(self, d, views=6, res=64, grid=8, width=64):
        super().__init__()
        c, layers, r = views * 6, [], res
        while r > grid:
            layers += [nn.Conv2d(c, width, 3, stride=2, padding=1), nn.GELU()]
            c, r = width, r // 2
        self.net = nn.Sequential(*layers, nn.Conv2d(c, d, 1))
        self.pos = nn.Parameter(torch.zeros(grid * grid, d))

    def forward(self, x):  # (B, views*6, res, res) -> (B, grid*grid, d)
        return self.net(x).flatten(2).transpose(1, 2) + self.pos


class PartEncoder(nn.Module):
    """Stub for the per-part encoder (D30-digest cached): a part's feature vector -> one token."""

    def __init__(self, d, n_in=64):
        super().__init__()
        self.n_in = n_in
        self.net = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, x):
        return self.net(x)


class PolyBrain(nn.Module):
    def __init__(self, cfg, d=256, layers=6, heads=8, views=6, res=64, grid=8, cond=4):
        super().__init__()
        self.d, self.views, self.res, self.cond = d, views, res, cond
        self.fields = fields(cfg)
        self.canvas = Canvas(d, views, res, grid)
        self.parts = PartEncoder(d)
        self.palette = nn.Linear(3, d)
        self.summary = nn.Parameter(torch.zeros(1, 1, d))
        self.null = nn.Parameter(torch.zeros(1, 1, d))  # pointer target "no parent / root"
        self.kind = nn.Embedding(TOKEN_KINDS, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.trunk = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.policy = nn.ModuleDict({k: nn.Linear(d, axes * n) for k, (axes, n) in self.fields.items()})
        self.residual = nn.Linear(d, RESIDUALS)
        self.value = nn.Linear(d, 1)
        self.stop = nn.Linear(d, 1)
        self.blueprint = nn.Linear(d, BLUEPRINT_PARTS + 5)
        self.pointer = nn.Linear(d, d)

    def forward(self, parts, mask, canvas, cond, palette, pal_mask):
        """parts (B, P, d) cached part tokens, mask (B, P) True = padding, canvas (B, views*6, res, res),
        cond (B, cond, d), palette (B, 8, 3) RGB in [0, 1], pal_mask (B, 8) True = padding. Returns head outputs;
        3-axis policy fields come as (B, 3, classes)."""
        b, k = parts.shape[0], self.kind.weight
        c = self.canvas(canvas)
        x = torch.cat([self.summary.expand(b, -1, -1) + k[0], self.null.expand(b, -1, -1) + k[0], parts + k[1],
                       c + k[2], cond + k[3], self.palette(palette) + k[4]], 1)
        no = lambda n: torch.zeros(b, n, dtype=torch.bool)  # noqa: E731
        pad = torch.cat([no(2), mask, no(c.shape[1] + cond.shape[1]), pal_mask], 1)
        h = self.norm(self.trunk(x, src_key_padding_mask=pad))
        s, p = h[:, 0], h[:, 1:2 + parts.shape[1]]  # the null slot + the parts
        ptr = torch.einsum("bd,bpd->bp", self.pointer(s), p).masked_fill(torch.cat([no(1), mask], 1), float("-inf"))
        policy = {f: self.policy[f](s).view(b, axes, n) if axes > 1 else self.policy[f](s)
                  for f, (axes, n) in self.fields.items()}
        return {"policy": policy, "residual": self.residual(s), "value": torch.sigmoid(self.value(s)),
                "stop": self.stop(s), "blueprint": self.blueprint(s), "pointer": ptr}


def make(preset, cfg, res=64):
    d, layers, heads = PRESETS[preset]
    return PolyBrain(cfg, d, layers, heads, res=res)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def example_inputs(model, batch, parts, generator=None):
    g = generator or torch.Generator().manual_seed(0)
    mask = torch.zeros(batch, parts, dtype=torch.bool)
    mask[:, parts * 3 // 4:] = True  # a quarter padding, like a part-way program
    pal_mask = torch.zeros(batch, PALETTE, dtype=torch.bool)
    pal_mask[:, 5:] = True
    return (torch.randn(batch, parts, model.d, generator=g), mask,
            torch.randn(batch, model.views * 6, model.res, model.res, generator=g),
            torch.randn(batch, model.cond, model.d, generator=g),
            torch.rand(batch, PALETTE, 3, generator=g), pal_mask)
