"""actions_v1 legality: ONE module for the dataset, the loss and the decoder (step-7 advisor review change 4).

The mask of a head field is a function of the tokens before it (and the fields already chosen in its token):
  grammar      next token types: fields.AFTER, plus: no PART after parts_max parts; after PRE, POSE only once an
               ARRAY or MIRROR_OP followed (normal form: PRE exists only for them)
  limits       the table's classes are the IR limits (fields.classes), so every class index is in range
  colour       < the program's palette size (and < palette_max)
  pointer      an earlier part (index < parts so far) or root; the first part is a root
  variant      fields of another op kind / prim type / array mode are never asked (fields.flatten skips them)
  width        rule B (width_mask.legal_bins) for inset / bevel widths and a non-zero extrude inset, given the w_max
               the caller measured on the built prefix (a width field with no legal bin must be masked upstream:
               width_mask.require_legal raises)
masked_log_softmax applies a mask to logits (torch), the same everywhere.
"""
import numpy as np

from . import fields as F
from . import width_mask as W

WIDTH_FIELDS = {("OP", "inset", "width"), ("OP", "bevel", "width"), ("OP", "extrude", "inset")}


def next_types(prefix, t):
    """Boolean mask over fields.TYPES for the token after `prefix` (a token list starting with BEGIN)."""
    allowed = set(F.AFTER[prefix[-1]["t"]]) if prefix else {"BEGIN"}
    if sum(x["t"] == "PART" for x in prefix) >= t["parts_max"]:
        allowed.discard("PART")
    last_pre = max((i for i, x in enumerate(prefix) if x["t"] == "PRE"), default=None)
    last_part = max((i for i, x in enumerate(prefix) if x["t"] == "PART"), default=None)
    if last_pre is not None and last_part is not None and last_pre > last_part:
        if not any(x["t"] in ("ARRAY", "MIRROR_OP") for x in prefix[last_pre + 1:]):
            allowed.discard("POSE")
    return np.array([ty in allowed for ty in F.TYPES])


def n_classes(t, spec, name):
    head = spec["head"]
    if head == "pointer":
        return t["parts_max"] + 1
    if head == "cat":
        return len(F.classes(t, spec))
    raise ValueError(f"{name}: a {head} head has no class list here")


def field_mask(prefix, typ, name, t, d=None, wmax=None, c=None, kind=None):
    """Boolean mask over the classes of field `name` (a table field name, or `name.sign` / `name.present` /
    `name[a].coarse` style sub-fields) of a `typ` token after `prefix`. For an OP width field, `kind` (its op kind),
    `d` (the program's D) and `wmax` (measured on the built prefix) apply rule B; without wmax the bins are open."""
    base = name.split(".")[0].split("[")[0]
    spec = t["tokens"][typ]["fields"][base]
    sub = name[len(base):]
    if sub in (".sign", ".present"):
        return np.ones(2, bool)
    if spec["head"] == "pointer":
        parts = sum(x["t"] == "PART" for x in prefix)
        m = np.zeros(t["parts_max"] + 1, bool)
        m[:min(parts, t["parts_max"])] = True
        m[t["parts_max"]] = True  # root
        return m
    if spec["head"] == "cat":
        k = n_classes(t, spec, name)
        m = np.ones(k, bool)
        if typ == "PART" and base == "colour":
            pal = len(prefix[0]["palette"])
            m[min(pal, t["palette_max"]):] = False
        return m
    q = t["quant"][spec["quant"]]
    if spec["quant"] == "translate":
        n = q["fine"] if sub.endswith(".fine") else q["bins"] // q["fine"]
        return np.ones(n, bool)
    if spec["quant"] == "rotate":
        return np.ones(round(360 / q["step_deg"]), bool)
    if spec["quant"] == "unit":
        return np.ones(q["bins"], bool)
    n = q["bins"]
    if spec["quant"] == "length" and wmax is not None and (typ, kind, base) in WIDTH_FIELDS:
        return np.asarray(W.require_legal(d, wmax, c), bool)
    return np.ones(n, bool)


def check_tokens(tokens, t=None, cfg=None):
    """Every real token type and class of `tokens` is legal under its prefix (the review's legality test).
    Returns the list of violations [(token index, field, class)]."""
    t = t or F.table()
    bad = []
    rows = F.flatten(tokens, cfg)
    for i, f, k, _ in rows:
        prefix = tokens[:i]
        typ = tokens[i]["t"]
        if f == "token":
            if i and not next_types(prefix, t)[k]:
                bad.append((i, f, k))
            continue
        m = field_mask(prefix, typ, f, t)
        if not (0 <= k < len(m)) or not m[k]:
            bad.append((i, f, k))
    return bad


def masked_log_softmax(logits, mask):
    """log-softmax over the legal classes only (illegal -> -inf). `mask` must keep one class per row."""
    import torch
    mask = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
    if not bool(mask.any(-1).all()):
        raise ValueError("a row with no legal class")
    return torch.log_softmax(logits.masked_fill(~mask, float("-inf")), -1)
