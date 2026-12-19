"""PolyBrain v1: the step-7 architecture (advisor review 15 Dec, changes 1 and 4-6). brain.py stays the frozen STOP C
reference (nano_spike*.py).

Sequence (trunk input), one per decoding position:
  summary, null (pointer "root"), committed part tokens (PartEncoder(part_features) + order + parent embeddings),
  ONE open-part token (PartEncoder(open_part_features) mixed with a GRUCell state over the open part's emitted tokens;
  the GRU resets at PART), canvas tokens (state.state_canvas of the committed parts and the target, model.canvas:
  4 views, res 64, grid 4 = 16 tokens), cond tokens (budget tier, view mask (constant: masks off), log D),
  palette tokens.
Heads (fields.head_specs, the field table): conditional field decoding on the summary s:
  token type (END probability = stop) -> h = s + type + the variant selector (prim type / op kind / array mode)
  -> every field of the token from h; translate fine from h + its coarse class; per-bin residuals (loss on the true
  bin, decode reads the chosen bin, in step units, |r| <= .5 by tanh); the parent pointer attends over null + parts;
  blueprint = part-count class at the first PART position. No trunk value head (the value is the STOP C LeafHead on
  the detached trunk memory). Every logit goes through legality.masked_log_softmax.
"""
from itertools import zip_longest

import torch
import torch.nn.functional as Fn
from torch import nn

from . import fields as F
from .brain import PRESETS, Canvas, PartEncoder
from .leaf import LeafHead
from .legality import masked_log_softmax
from .part_features import N_IN

KINDS = {"summary": 0, "part": 1, "canvas": 2, "cond": 3, "palette": 4, "open": 5}  # brain.TOKEN_KINDS = 8 slots
BUDGETS = ("tiny", "small", "medium", "large")


def hkey(typ, key):
    return f"{typ}|{key}".replace(".", "_").replace("[", "_").replace("]", "")


class BrainV1(nn.Module):
    def __init__(self, cfg, d=256, layers=6, heads=8, table=None):
        super().__init__()
        t = self.t = table or F.table()
        c = cfg["model"]["canvas"]
        self.d, self.views, self.res = d, len(c["views"]), c["res"]
        self.pmax = t["parts_max"]
        self.specs = [s for s in F.head_specs(t) if s[1] != "parent"]
        self.canvas = Canvas(d, self.views, self.res, c["grid"])
        self.parts = PartEncoder(d, N_IN)
        self.order = nn.Embedding(self.pmax, d)
        self.parent = nn.Embedding(self.pmax + 1, d)  # index pmax = root
        self.open_mix = nn.Linear(2 * d, d)
        self.gru = nn.GRUCell(d, d)
        self.palette = nn.Linear(3, d)
        self.budget = nn.Embedding(len(BUDGETS), d)
        self.viewmask = nn.Parameter(torch.zeros(1, 1, d))
        self.scale = nn.Linear(1, d)
        self.summary = nn.Parameter(torch.zeros(1, 1, d))
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.kind = nn.Embedding(8, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.trunk = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.type_emb = nn.Embedding(len(F.TYPES), d)
        self.token_head = nn.Linear(d, len(F.TYPES))
        self.heads = nn.ModuleDict({hkey(ty, k): nn.Linear(d, n) for ty, k, n, _, _ in self.specs})
        self.res_heads = nn.ModuleDict({hkey(ty, k): nn.Linear(d, n) for ty, k, n, r, _ in self.specs if r})
        self.cls_emb = nn.ModuleDict({hkey(ty, k): nn.Embedding(n, d) for ty, k, n, _, _ in self.specs})
        self.cls_emb[hkey("PART", "parent")] = nn.Embedding(self.pmax + 1, d)
        self.res_vec = nn.ParameterDict({hkey(ty, k): nn.Parameter(torch.zeros(d)) for ty, k, _, r, _ in self.specs if r})
        self.pointer = nn.Linear(d, d)
        self.blueprint = nn.Linear(d, self.pmax)  # part count 1 .. parts_max
        self.value_q = nn.Parameter(torch.zeros(1, 1, d))
        self.leaf = LeafHead(d, heads)  # Q3: trained in its own stage on the frozen trunk (scripts/train_value_step7)

    # ------------------------------------------------------------ open part (GRU over its emitted tokens)
    def token_embedding(self, rows):
        """GRU input of one emitted token from its flatten() rows [(field, class, residual)] (row 0 = token)."""
        typ = F.TYPES[rows[0][1]]
        e = self.type_emb.weight[rows[0][1]]
        for f, k, r in rows[1:]:
            key = hkey(typ, f)
            e = e + self.cls_emb[key].weight[k]
            if r is not None:
                e = e + r * self.res_vec[key]
        return e

    def open_step(self, state, rows):
        """One incremental GRU step (search: cached per node). PART resets first; POSE/BEGIN/END reset to zeros."""
        typ = F.TYPES[rows[0][1]]
        if typ in ("POSE", "BEGIN", "END"):
            return self.null.new_zeros(self.d)
        if state is None or typ == "PART":
            state = self.null.new_zeros(self.d)
        return self.gru(self.token_embedding(rows)[None], state[None])[0]

    def open_state_of(self, rows_list):
        """GRU state after the open part's tokens so far (PART first), full recompute; zeros when none."""
        state = self.null.new_zeros(self.d)
        for rows in rows_list:
            state = self.open_step(state, rows)
        return state

    def open_states_batch(self, open_rows):
        """Like stacking open_state_of, with one GRUCell call per step over just the active samples."""
        state = self.null.new_zeros(len(open_rows), self.d)
        # Each token is a weighted sum of type, classes and residual vectors, in token_embedding order.
        # Only concatenate heads used in this batch: unused parameters must keep grad=None for AdamW.
        tables = [self.type_emb.weight]
        base = self.type_emb.num_embeddings
        classes, residuals = {}, {}
        indices, weights, offsets = [], [], []
        samples, sizes = [], []
        for step, tokens in enumerate(zip_longest(*open_rows)):
            start = len(samples)
            for i, rows in enumerate(tokens):
                if rows is None:
                    continue
                ti = rows[0][1]
                typ = F.TYPES[ti]
                assert (typ == "PART") == (step == 0), "PART must occur only at the start of each open part"
                samples.append(i)
                offsets.append(len(indices))
                indices.append(ti)
                weights.append(1.)
                for field, cls, r in rows[1:]:
                    key = hkey(typ, field)
                    if key not in classes:
                        classes[key] = base
                        tables.append(self.cls_emb[key].weight)
                        base += self.cls_emb[key].num_embeddings
                    indices.append(classes[key] + cls)
                    weights.append(1.)
                    if r is not None:
                        if key not in residuals:
                            residuals[key] = base
                            tables.append(self.res_vec[key][None])
                            base += 1
                        indices.append(residuals[key])
                        weights.append(r)
            sizes.append(len(samples) - start)
        if not samples:
            return state

        # Transfer the flat indices together. Each step selects and writes back the same batch rows,
        # so shorter sequences keep their last state and empty ones keep the initial zeros.
        packed = torch.tensor(indices + offsets + samples, dtype=torch.long, device=state.device)
        ids, starts, active = packed.split([len(indices), len(offsets), len(samples)])
        inputs = Fn.embedding_bag(ids, torch.cat(tables), starts, mode="sum",
                                  per_sample_weights=state.new_tensor(weights))
        for x, batch in zip(inputs.split(sizes), active.split(sizes)):
            update = self.gru(x, state.index_select(0, batch))
            # GRUCell can return bf16 under CUDA autocast. index_copy requires matching dtypes.
            state = state.index_copy(0, batch, update.to(state.dtype))
        return state

    def open_states(self, token_rows):
        """Full recompute: GRU state BEFORE each token of a program (zeros when no part is open, i.e. at the first
        token and after POSE). token_rows: per token, its flatten() rows."""
        out, state = [], self.null.new_zeros(self.d)
        for rows in token_rows:
            out.append(state)
            typ = F.TYPES[rows[0][1]]
            state = self.null.new_zeros(self.d) if typ in ("POSE", "BEGIN", "END") else self.open_step(state, rows)
        return torch.stack(out)

    # ------------------------------------------------------------ trunk
    def canvas_tokens(self, state, target, palette):
        """(B, grid², d) canvas tokens of state + (target - state), palette colours (0 = background)."""
        B = state.shape[0]
        lut = torch.cat([palette.new_zeros(B, 1, 3), palette], 1)

        def rgb(x):  # (B,V,R,R) -> (B,V,3,R,R)
            idx = x.long().clamp(max=lut.shape[1] - 1).flatten(1)
            img = torch.gather(lut, 1, idx[..., None].expand(-1, -1, 3)).view(B, self.views, self.res, self.res, 3)
            return img.permute(0, 1, 4, 2, 3)
        st, tg = rgb(state), rgb(target)
        return self.canvas(torch.cat([st, tg - st], 2).flatten(1, 2))

    def _value_query(self, child):
        """Query tokens [value_q, open_part, child_canvas] shared by value() and value_shared()."""
        k = self.kind.weight
        B = child["open_feat"].shape[0]
        op = self.open_mix(torch.cat([self.parts(child["open_feat"]), child["open_state"]], -1))[:, None] + k[5]
        cv = self.canvas_tokens(child["state"], child["target"].expand(B, -1, -1, -1),
                                child["palette"].expand(B, -1, -1)) + k[2]
        return torch.cat([self.value_q.expand(B, -1, -1) + k[6], op, cv], 1)

    def value(self, memory, pad, child):
        """Q3 leaf value of children: LeafHead(query, parent memory DETACHED). memory/pad: the parent's forward()
        h and pad, one row per child (expand a shared parent). child: open_feat (B,N_IN), open_state (B,d) (the open
        part's GRU state after the child token), state (B,V,R,R) the child's committed canvas, target, palette.
        Query = [value token, child open-part token, child canvas tokens] (STOP C leaf: summary + new part + canvas)."""
        return self.leaf(self._value_query(child), memory.detach(), pad)[:, 0]

    def value_shared(self, h, pad, children):
        """Q3 leaf value of K children sharing one parent's trunk memory h (1, L, d) and pad (1, L)."""
        if h.shape[0] != 1:
            raise ValueError(f"value_shared expects a single parent memory (1, L, d), got {tuple(h.shape)}")
        if children["open_feat"].shape[0] == 0:
            return h.new_empty(0)
        return self.leaf.forward_shared(self._value_query(children), self.leaf.memory_kv(h.detach()), pad)[:, 0]

    def forward(self, b):
        """b: parts (B,P,N_IN), part_pad (B,P) True = padding, parents (B,P) long (-1 = root), open_feat (B,N_IN),
        open_state (B,d) or open_rows, state (B,V,R,R) uint8, target (B,V,R,R) uint8, palette (B,8,3) in [0,1],
        pal_pad (B,8), budget (B,) long, logd (B,1).
        Returns (s (B,d), pointer keys (B,1+P,d), memory (B,L,d), memory pad)."""
        B, P = b["parts"].shape[:2]
        k = self.kind.weight
        if "open_state" not in b:
            b = dict(b, open_state=self.open_states_batch(b["open_rows"]))
        par = b["parents"].clamp(min=-1)
        par = torch.where(par < 0, torch.full_like(par, self.pmax), par)
        pt = self.parts(b["parts"]) + self.order(torch.arange(P, device=par.device).expand(B, P)) + self.parent(par) + k[1]
        op = self.open_mix(torch.cat([self.parts(b["open_feat"]), b["open_state"]], -1))[:, None] + k[5]
        cv = self.canvas_tokens(b["state"], b["target"], b["palette"]) + k[2]
        cond = torch.cat([self.budget(b["budget"])[:, None], self.viewmask.expand(B, -1, -1),
                          self.scale(b["logd"])[:, None]], 1) + k[3]
        x = torch.cat([self.summary.expand(B, -1, -1) + k[0], self.null.expand(B, -1, -1) + k[0], pt, op, cv, cond,
                       self.palette(b["palette"]) + k[4]], 1)
        no = lambda n: torch.zeros(B, n, dtype=torch.bool, device=par.device)  # noqa: E731
        pad = torch.cat([no(2), b["part_pad"], no(1 + cv.shape[1] + cond.shape[1]), b["pal_pad"]], 1)
        h = self.norm(self.trunk(x, src_key_padding_mask=pad))
        return h[:, 0], h[:, 1:2 + P], h, pad

    # ------------------------------------------------------------ heads
    def selector(self, typ):
        return F.SELECTOR.get(typ)

    def field_state(self, s, typ, sel=None):
        """h for the fields of a `typ` token (B,d); sel = (B,) class of its variant selector, teacher-forced."""
        h = s + self.type_emb.weight[F.TYPES.index(typ)]
        if sel is not None:
            h = h + self.cls_emb[hkey(typ, self.selector(typ))](sel)
        return h

    def field_logits(self, h, typ, key, coarse=None):
        x = h if coarse is None else h + self.cls_emb[hkey(typ, key.replace(".fine", ".coarse"))](coarse)
        logits = self.heads[hkey(typ, key)](x)
        res = torch.tanh(self.res_heads[hkey(typ, key)](x)) / 2 if hkey(typ, key) in self.res_heads else None
        return logits, res

    def pointer_logits(self, h, keys, part_pad):
        """(B, 1+P): null (root) first, then the parts; padding masked."""
        logits = torch.einsum("bd,bpd->bp", self.pointer(h), keys)
        return logits.masked_fill(torch.cat([torch.zeros_like(part_pad[:, :1]), part_pad], 1), float("-inf"))

    def loss(self, b, y, masks=None, *, exclude_role_from_nll=False):
        """Teacher-forced loss of one target token per sample. y: type (B,) long; fields {key: (class (B,) long, -1 =
        absent, residual (B,) float)} keyed by (typ, field) as flatten() names them; first (B,) bool = first PART
        position, parts (B,) long = the program's part count. masks: {"token": (B,9)} | {(typ, key): (B,n)} bool.
        exclude_role_from_nll applies only to the detached per-token policy NLL reported by R6."""
        def log_probs(logits, mask):
            # Keep both the reduction and the per-token selection accumulator in fp32 under autocast.
            return masked_log_softmax(logits.float(), mask)

        masks = masks or {}
        s, keys, _, _ = self(b)
        out = {}
        tm = masks.get("token", torch.ones(len(s), len(F.TYPES), dtype=torch.bool, device=s.device))
        tok_nll = -log_probs(self.token_head(s), tm).gather(1, y["type"][:, None])[:, 0]
        out["token"] = tok_nll.mean()
        per = tok_nll.detach().clone()  # per-sample policy NLL summed over the token's fields (selection rule)
        ce, hub, n_ce, n_res = s.new_zeros(()), s.new_zeros(()), 0, 0
        for ti, typ in enumerate(F.TYPES):
            rows = y["type"] == ti
            if not rows.any():
                continue
            sel_key = self.selector(typ)
            sel = y["fields"].get((typ, sel_key), (None,))[0] if sel_key else None
            h0 = self.field_state(s, typ)  # the selector itself is predicted without its own answer
            h = h0 if sel is None else self.field_state(s, typ, sel.clamp(min=0))
            for ty, key, n, has_r, _ in F.head_specs(self.t):
                if ty != typ or (typ, key) not in y["fields"]:
                    continue
                cls, res = y["fields"][(typ, key)]
                use = rows & (cls >= 0)
                if not use.any():
                    continue
                if key == "parent":
                    lp = self.pointer_logits(h, keys, b["part_pad"])
                    target = torch.where(cls == self.pmax, torch.zeros_like(cls), cls + 1)
                    m = masks.get((typ, key))
                    if m is not None:  # legality layout: part k at k, root at parts_max -> root first
                        m = torch.cat([m[:, self.pmax:], m[:, :lp.shape[1] - 1]], 1)
                    lsm = log_probs(lp, torch.isfinite(lp) if m is None else (m & torch.isfinite(lp)))
                    ce = ce - lsm[use, target[use]].sum()
                    per[use] -= lsm[use, target[use]].detach()
                    n_ce += int(use.sum())
                    continue
                coarse = None
                if key.endswith(".fine"):
                    coarse = y["fields"][(typ, key.replace(".fine", ".coarse"))][0].clamp(min=0)
                logits, r = self.field_logits(h0 if key == sel_key else h, typ, key, coarse)
                m = masks.get((typ, key), torch.ones_like(logits, dtype=torch.bool))
                lsm = log_probs(logits[use], m[use])
                target_lp = lsm.gather(1, cls[use, None])
                ce = ce - target_lp.sum()
                if not (exclude_role_from_nll and typ == "PART" and key == "role"):
                    per[use] -= target_lp[:, 0].detach()
                n_ce += int(use.sum())
                if has_r and r is not None:
                    pred = r[use].gather(1, cls[use, None])[:, 0]
                    hub = hub + Fn.huber_loss(pred.float(), res[use].clamp(-0.5, 0.5), reduction="sum", delta=0.1)
                    n_res += int(use.sum())
        out["fields"] = ce / max(n_ce, 1)
        out["residual"] = hub / max(n_res, 1)
        first = y.get("first")
        if first is not None and first.any():
            out["blueprint"] = Fn.cross_entropy(self.blueprint(s[first]).float(),
                                                 (y["parts"][first] - 1).clamp(0, self.pmax - 1))
        else:
            out["blueprint"] = s.new_zeros(())
        out["total"] = out["token"] + out["fields"] + out["residual"] + 0.1 * out["blueprint"]
        out["per_token_nll"] = per
        return out

    @torch.no_grad()
    def greedy_token(self, b, mask_fn=None):
        """Greedy decode of ONE token for a batch of 1: flatten()-style rows [(field, class, residual)] (row 0 =
        ("token", type)). mask_fn(typ, key, rows_so_far) -> bool mask or None (legality; None = all legal).
        = topk_tokens(K=1): one path for greedy and the beam."""
        choices, _ = self.topk_tokens(b, mask_fn, 1)
        if not choices:
            raise ValueError("no legal token")
        return choices[0][0]

    def topk_tokens(self, b, mask_fn=None, k=16, trunk=None):
        """The k most likely legal tokens of a batch of 1 by a field-level beam inside the token (fields in the
        table order, each partial token keeps its own variant): [(rows, log-prob)] best first, ties broken by class
        index (so k = 1 is the argmax path), and the trunk outputs (s, keys, h, pad) for the value head.
        PART role uses its masked argmax and contributes zero to the log-prob score (D59).
        A partial token with no legal continuation drops out. The result can be empty."""
        mask_fn = mask_fn or (lambda *a: None)
        s, keys, hm, pad = trunk if trunk is not None else self(b)

        def masked(logits, mk):
            return logits if mk is None else logits.masked_fill(~torch.as_tensor(mk, device=logits.device),
                                                                float("-inf"))

        def lsm(logits, mk):
            lg = masked(logits, mk)
            # top filters out -inf. Avoid producing NaNs by normalising an all-masked field.
            return torch.log_softmax(lg, -1) if torch.isfinite(lg).any() else lg

        def top(lp, n):
            order = sorted(range(lp.shape[0]), key=lambda j: (-float(lp[j]), j))
            return [j for j in order[:n] if torch.isfinite(lp[j])]

        lt = lsm(self.token_head(s)[0], mask_fn(None, "token", []))
        parts = []
        for ti in top(lt, k):
            typ = F.TYPES[ti]
            parts.append({"rows": [("token", ti, None)], "lp": float(lt[ti]), "typ": typ, "var": None, "chosen": {},
                          "h": self.field_state(s, typ)})
        for ty, key, n, has_r, when in F.head_specs(self.t):
            grown = []
            for q in parts:
                typ, sel_key = q["typ"], self.selector(q["typ"])
                skip = ty != typ or (when and q["var"] not in when and key != sel_key) or \
                    (key.endswith(".fine") and key.replace(".fine", ".coarse") not in q["chosen"]) or \
                    (key != "parent" and ".present" not in key and any(
                        r[0] == f"{key.split('.')[0].split('[')[0]}.present" and r[1] == 0 for r in q["rows"]))
                if skip:
                    grown.append(q)
                    continue
                if key == "parent":
                    lp = lsm(self.pointer_logits(q["h"], keys, b["part_pad"])[0], mask_fn(typ, key, q["rows"]))
                    for j in top(lp, k):
                        c = self.pmax if j == 0 else j - 1
                        grown.append(dict(q, rows=q["rows"] + [(key, c, None)], lp=q["lp"] + float(lp[j]),
                                          chosen={**q["chosen"], key: c}))
                    continue
                coarse = (torch.tensor([q["chosen"][key.replace(".fine", ".coarse")]], device=s.device)
                          if key.endswith(".fine") else None)
                logits, r = self.field_logits(q["h"], typ, key, coarse)
                mk = mask_fn(typ, key, q["rows"])
                if typ == "PART" and key == "role":
                    role_logits = masked(logits[0], mk)
                    j = int(role_logits.argmax())  # first maximum wins ties
                    if torch.isfinite(role_logits[j]):
                        grown.append(dict(q, rows=q["rows"] + [(key, j, None)], chosen={**q["chosen"], key: j}))
                    continue
                lp = lsm(logits[0], mk)
                for j in top(lp, k):
                    g = dict(q, rows=q["rows"] + [(key, j, float(r[0, j]) if has_r and r is not None else None)],
                             lp=q["lp"] + float(lp[j]), chosen={**q["chosen"], key: j})
                    if key == sel_key:
                        g["var"] = F.classes(self.t, self.t["tokens"][typ]["fields"][key])[j]
                        g["h"] = self.field_state(s, typ, torch.tensor([j], device=s.device))
                    grown.append(g)
            parts = sorted(grown, key=lambda q: -q["lp"])[:k]  # stable: equal log-probs keep their order
        return [(q["rows"], q["lp"]) for q in parts], (s, keys, hm, pad)


def load_weights(model, state_dict):
    """Strict load, except that a policy-only checkpoint (before the value stage) may lack leaf.* and value_q."""
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    bad = [k for k in missing if not (k.startswith("leaf.") or k == "value_q")]
    if unexpected or bad:
        raise RuntimeError(f"checkpoint does not match: missing {bad[:5]} unexpected {unexpected[:5]}")
    model._missing_value_weights = [k for k in missing if k.startswith("leaf.") or k == "value_q"]
    return missing


def make(preset, cfg, table=None):
    d, layers, heads = PRESETS[preset]
    return BrainV1(cfg, d, layers, heads, table)
