"""Step-7 value data (Q3): the child inputs of a labelled sibling, and their store record.

child_inputs(table, t, sib, tgt, cfg)  the value head's child after table[:t] + [sib] (decode_v1.prefix_inputs, the
                                       search path): open-part features, the committed canvas; an END child keeps
                                       the parent's committed canvas and drops the open part (value_labels' early END)
child_open_rows(parent_rows, sib_rows) the child's open-part token rows from its parent's (PART resets; POSE / END
                                       close the part): what BrainV1.open_state_of reads
pack(labels, table, tgt, cfg) -> (rec, arrays)   one record per program (its label rows, errors counted by the caller)
unpack(rec, arrays, parents) -> children         with the parent policy samples (precompute.unpack) of the program

A child row: t (the parent position: policy sample i = t), label, class, kind, open (N_IN,), open_rows, state (the
parent's at t when the sibling commits nothing). The expert child (label 1.0) is policy sample t + 1 (expert_child).
"""
import math

import numpy as np

from . import fields as F
from .decode_v1 import prefix_inputs
from .part_features import N_IN
from .precompute import FIELDS, _fid

CLASSES = ("same_op", "next_op", "new_part", "pose", "end")
KINDS = ("same", "early_pose", "early_end", "expert")


def child_inputs(table, t, sib, tgt, cfg, tt=None, cache=None):
    if sib["t"] == "END":
        s = prefix_inputs(table[:t], tgt, cfg, tt, cache)
        return {"open": np.zeros(N_IN), "open_rows": [], "state": s["state"]}
    s = prefix_inputs(table[:t] + [sib], tgt, cfg, tt, cache)
    return {"open": s["open"], "open_rows": s["open_rows"], "state": s["state"]}


def child_open_rows(parent_rows, sib_rows):
    typ = F.TYPES[sib_rows[0][1]]
    if typ == "PART":
        return [sib_rows]
    if typ in ("POSE", "END"):
        return []
    return list(parent_rows) + [sib_rows]


def token_rows(prefix, tok, cfg):
    """flatten() rows [(field, class, residual)] of `tok` after `prefix` (flatten checks the grammar)."""
    i = len(prefix)
    return [(f, k, r) for j, f, k, r in F.flatten(list(prefix) + [tok], cfg) if j == i]


def pack(labels, table, tgt, cfg, parent_states, counts=None):
    """labels: value_labels rows of one program (a kernel-error row has label 0 and its sibling: kept when its child
    can be shown; a row with no sibling is skipped). parent_states: {t: state} of the policy samples. counts: a
    Counter for the child errors. -> (rec, arrays) or (None, None) when no row has a child."""
    tt = F.table()
    cache = {}
    ts, lab, cls, kind, opens, sidx, states, rows = [], [], [], [], [], [], [], []
    for r in labels:
        if r["sibling"] is None:
            continue
        sib = r["sibling"]
        try:
            c = child_inputs(table, r["t"], sib, tgt, cfg, tt, cache)
        except Exception as e:  # noqa: BLE001 - a child that cannot be shown (its own part fails): counted
            if counts is not None:
                counts["child_error:" + type(e).__name__] += 1
            continue
        j = len(ts)
        ts.append(r["t"])
        lab.append(r["label"])
        cls.append(CLASSES.index(r["class"]))
        kind.append(KINDS.index(r["kind"]))
        opens.append(np.asarray(c["open"], np.float32))
        if np.array_equal(c["state"], parent_states[r["t"]]):
            sidx.append(-1)
        else:
            sidx.append(len(states))
            states.append(c["state"])
        typ = sib["t"]
        for f, k, res in token_rows(table[:r["t"]], sib, cfg):
            rows.append((j, _fid(typ, f), k, np.nan if res is None else res))
    if not ts:
        return None, None
    V, R = parent_states[ts[0]].shape[0], parent_states[ts[0]].shape[1]
    arrays = {"v_t": np.asarray(ts, np.int64), "v_label": np.asarray(lab, np.float32),
              "v_class": np.asarray(cls, np.int64), "v_kind": np.asarray(kind, np.int64),
              "v_open": np.stack(opens), "v_state_idx": np.asarray(sidx, np.int64),
              "v_states": np.stack(states) if states else np.zeros((0, V, R, R), np.uint8),
              "v_rows": np.asarray(rows, np.float64)}
    return {"n_children": len(ts)}, arrays


def unpack(rec, arrays, parents):
    """Children of one program. parents: its policy samples (precompute.unpack; sample i at index i - 1)."""
    by = {}
    for j, fid, k, res in arrays["v_rows"]:
        by.setdefault(int(j), []).append((FIELDS[int(fid)][1], int(k), None if math.isnan(res) else float(res)))
    out = []
    for j in range(rec["n_children"]):
        t = int(arrays["v_t"][j])
        p = parents[t - 1]
        assert p["i"] == t
        si = int(arrays["v_state_idx"][j])
        out.append({"t": t, "parent": p, "label": float(arrays["v_label"][j]),
                    "class": CLASSES[int(arrays["v_class"][j])], "kind": KINDS[int(arrays["v_kind"][j])],
                    "open": arrays["v_open"][j], "open_rows": child_open_rows(p["open_rows"], by[j]),
                    "state": p["state"] if si < 0 else arrays["v_states"][si]})
    return out


def expert_child(parents, t):
    """The expert's own child at parent position t (label 1.0 by construction): policy sample t + 1."""
    p, c = parents[t - 1], parents[t]
    assert p["i"] == t and c["i"] == t + 1
    return {"t": t, "parent": p, "label": 1.0, "class": None, "kind": "expert", "open": c["open"],
            "open_rows": c["open_rows"], "state": c["state"]}
