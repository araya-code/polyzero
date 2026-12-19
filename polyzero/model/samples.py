"""Step-7 training samples of one program (the data precompute's reference function; advisor review Q2/Q4):
one sample per decoding position i >= 1 (the target is token i, the state is tokens[:i]).

The program is first encoded with the field table's codec and decoded (with residuals): `dec` is what is built (R13)
and the frame of every feature (centre, D = the program's built AABB diagonal = BEGIN's D).
Per position:
  parts       part_features of the committed parts (those with a POSE in the prefix), in the target frame
  parents     their parent indices (-1 root)
  open        open_part_features of the open part (ops emitted so far, its own local frame), or zeros (no open part)
  open_rows   flatten() rows of the open part's tokens so far (PART .. i-1): the GRU input
  state       state_canvas of the committed parts (changes only at POSE), target = the full program's canvas
  y           the target token's flatten() rows
  masks       legality: the token-type mask, colour / pointer / mirror masks, rule-B width masks (w_max measured on the open
              part's local mesh before the op, kernel.width_fit.op_wmax)
"""
import math

import numpy as np

from ..kernel import build
from ..kernel.build import _local
from ..kernel.width_fit import op_wmax
from ..ir.schema import Part
from ..render import frame
from . import actions as A
from . import fields as F
from . import legality as L
from . import width_mask as W
from .part_features import N_IN, part_features
from .state import committed, open_part_features, state_canvas


def _rgb(hexes):
    out = np.zeros((8, 3), np.float32)
    for i, h in enumerate(hexes[:8]):
        h = h.lstrip("#")
        out[i] = [int(h[j:j + 2], 16) / 255 for j in (0, 2, 4)]
    return out


def _body_ops(part, pre_token):
    """The decoded part's ops that its body tokens (PRIM, PRE?, OP/ARRAY/MIRROR_OP...) stand for, in token order;
    None where decode dropped a no-op PRE. A trailing xform is the POSE's (a PRE is always followed by an array or
    mirror op), so it is excluded."""
    ops = list(part.ops)
    if len(ops) > 1 and ops[-1].kind == "xform":
        ops = ops[:-1]
    out, rest = [ops[0]], ops[1:]
    if pre_token:
        if rest and rest[0].kind == "xform":
            out.append(rest[0])
            rest = rest[1:]
        else:
            out.append(None)
    return out + rest


def expert_tokens(prog, cfg, c=None, *, op_prefix=None, roles=None):
    """The table tokens of the built expert, in the decoded program's part order."""
    c = F.codec_options(F.table()) if c is None else c
    from .roles import decoded_roles

    original = A.encode(prog, cfg, c=c, op_prefix=op_prefix, roles=roles)
    dec = A.decode(original, cfg, c=c)
    order = [p.name for p in dec.parts]
    tokens = A.encode(dec, cfg, c=c, order=order, op_prefix=op_prefix, roles=decoded_roles(original, dec.parts))
    indices = {name: i for i, name in enumerate(order)}
    headers = (tok for tok in tokens if tok["t"] == "PART")
    for tok, part in zip(headers, dec.parts, strict=True):
        assert (tok["parent"], tok["colour"], tok["mirror"]) == (
            indices.get(part.parent), part.color, part.mirror), part.name
    return tokens, dec


def program_samples(prog, cfg, t=None, *, roles=None):
    t = t or F.table()
    c = F.codec_options(t)
    tokens, dec = expert_tokens(prog, cfg, c, roles=roles)
    d = tokens[0]["D"]
    built = build(dec, cfg)
    allv = np.concatenate([m.mesh.verts for m in built])
    centre, radius = frame(allv)
    feats, _, parents = part_features(dec, built)  # dec's parts are p0.. in part order
    names = [p.name for p in dec.parts]
    target = state_canvas(built, centre, radius, cfg)
    rows = F.flatten(tokens, cfg)
    by_tok = {}
    for i, f, k, r in rows:
        by_tok.setdefault(i, []).append((f, k, r))
    budget = tokens[0]["budget"]
    canvases = {}
    out = []
    n_parts = len(dec.parts)
    part_start, n_posed, pre_seen = None, 0, False
    for i in range(1, len(tokens)):
        prev = tokens[i - 1]
        if prev["t"] == "PART":
            part_start, pre_seen = i - 1, False
        if prev["t"] == "PRE":
            pre_seen = True
        if prev["t"] == "POSE":
            n_posed += 1
            part_start = None
        if n_posed not in canvases:
            canvases[n_posed] = state_canvas(committed(built, names[:n_posed]), centre, radius, cfg)
        tok = tokens[i]
        open_feat, open_rows, local_ops = np.zeros(N_IN), [], None
        if part_start is not None:
            part = dec.parts[n_posed]
            end = next(j for j in range(part_start, len(tokens)) if tokens[j]["t"] == "POSE")
            body = _body_ops(part, any(x["t"] == "PRE" for x in tokens[part_start:end]))
            m = i - part_start - 1  # body tokens emitted
            local_ops = [o for o in body[:m] if o is not None]
            if local_ops:
                open_feat = open_part_features(part, local_ops, d, dec.palette, budget, cfg)
            else:
                open_feat[48] = 1.0
            open_rows = [by_tok[j] for j in range(part_start, i)]
        prefix = tokens[:i]
        masks = {"token": L.next_types(prefix, t)}
        typ = tok["t"]
        y = by_tok[i]
        for f, k, r in y[1:]:
            base = f.split(".")[0].split("[")[0]
            if typ == "PART" and base in ("colour", "parent"):
                masks[(typ, f)] = L.field_mask(prefix, typ, f, t)
            if typ == "PART" and base == "mirror":
                parent = next(cls for name, cls, _ in y if name == "parent")
                masks[(typ, f)] = L.field_mask(prefix, typ, f, t, parent=parent)
            if typ == "OP" and (typ, tok["kind"], base) in L.WIDTH_FIELDS and "." not in f:
                sel = tok["edges"] if tok["kind"] == "bevel" else tok["faces"]
                mesh, _ = _local(Part("open", local_ops, None, 0, 0, "none"), cfg)
                wmax, _ = op_wmax(mesh, tok["kind"], sel, cfg, W.top_width(d, c), W.edges(d, c))
                masks[(typ, f)] = L.field_mask(prefix, typ, f, t, d=d, wmax=wmax, c=c, kind=tok["kind"])
        out.append({
            "i": i, "parts": feats[:n_posed], "parents": parents[:n_posed], "open": open_feat, "open_rows": open_rows,
            "state": canvases[n_posed], "target": target, "palette": _rgb(dec.palette),
            "pal_n": min(len(dec.palette), 8), "budget": budget, "logd": math.log(d), "y": y, "masks": masks,
            "first": i == 1, "n_parts": n_parts,
        })
    return out, tokens


BUDGETS = ("tiny", "small", "medium", "large")


def collate(samples, t=None):
    """Batch tensors for BrainV1: (b, y, masks). b["open_rows"] (a list) is turned into the GRU state by the model."""
    import torch
    t = t or F.table()
    B = len(samples)
    P = max(1, max(len(s["parts"]) for s in samples))
    parts = np.zeros((B, P, N_IN), np.float32)
    pad = np.ones((B, P), bool)
    par = np.full((B, P), -1, np.int64)
    for j, s in enumerate(samples):
        n = len(s["parts"])
        parts[j, :n], pad[j, :n], par[j, :n] = s["parts"], False, s["parents"]
    pal_pad = np.ones((B, 8), bool)
    for j, s in enumerate(samples):
        pal_pad[j, :s["pal_n"]] = False
    b = {"parts": torch.from_numpy(parts), "part_pad": torch.from_numpy(pad), "parents": torch.from_numpy(par),
         "open_feat": torch.from_numpy(np.stack([s["open"] for s in samples]).astype(np.float32)),
         "open_rows": [s["open_rows"] for s in samples],
         "state": torch.from_numpy(np.stack([s["state"] for s in samples])),
         "target": torch.from_numpy(np.stack([s["target"] for s in samples])),
         "palette": torch.from_numpy(np.stack([s["palette"] for s in samples])),
         "pal_pad": torch.from_numpy(pal_pad),
         "budget": torch.tensor([BUDGETS.index(s["budget"]) for s in samples]),
         "logd": torch.tensor([[s["logd"]] for s in samples], dtype=torch.float32)}
    specs = {(ty, k): n for ty, k, n, _, _ in F.head_specs(t)}
    y = {"type": torch.tensor([s["y"][0][1] for s in samples]), "fields": {},
         "first": torch.tensor([s["first"] for s in samples]), "parts": torch.tensor([s["n_parts"] for s in samples])}
    masks = {"token": torch.from_numpy(np.stack([s["masks"]["token"] for s in samples]))}
    for j, s in enumerate(samples):
        typ = F.TYPES[s["y"][0][1]]
        for f, k, r in s["y"][1:]:
            key = (typ, f)
            if key not in y["fields"]:
                y["fields"][key] = (torch.full((B,), -1, dtype=torch.long), torch.zeros(B))
            y["fields"][key][0][j] = k
            y["fields"][key][1][j] = 0.0 if r is None else r
        for key, m in s["masks"].items():
            if key == "token":
                continue
            if key not in masks:
                masks[key] = torch.ones(B, len(m), dtype=torch.bool)
            masks[key][j] = torch.from_numpy(np.asarray(m, bool))
    return b, y, masks
