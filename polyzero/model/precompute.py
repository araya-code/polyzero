"""Step-7 data precompute (advisor review Q4: store): one record per program, its arrays in store.py shards.

pack(samples, tokens) -> (record, arrays); unpack(record, arrays) -> the samples (program_samples' dicts, features as
float32 = what collate feeds the model). Arrays (per program):
  target (V,R,R) u8 · states (S,V,R,R) u8, one per committed-part count that occurs (the canvas changes only at POSE)
  parts (P,64) f32 · parents (P,) i64 · open (T-1,64) f32 (per position) · palette (8,3) f32
  rows (N,4) f64 [token index, field id, class, residual (nan = none)]  (flatten() of the tokens)
  mask_at (M,2) i64 [position, field id (-1 = token type)] · mask_bits (M,64) bool (padded)
Field ids: FIELDS = [("token", "token")] + [(typ, key) of fields.head_specs] (the table order).
"""
import math

import numpy as np

from . import fields as F

FIELDS = [("*", "token")] + [(ty, k) for ty, k, _, _, _ in F.head_specs()]
FID = {x: i for i, x in enumerate(FIELDS)}
WIDTH = 64


def _fid(typ, f):
    return FID[("*", "token")] if f == "token" else FID[(typ, f)]


def pack(samples, tokens):
    s0 = samples[0]
    rows, mask_at, mask_bits = [], [], []
    states, state_of = [], {}
    for s in samples:
        n = len(s["parts"])
        if n not in state_of:
            state_of[n] = len(states)
            states.append(s["state"])
        typ = F.TYPES[s["y"][0][1]]
        for f, k, r in s["y"]:
            rows.append((s["i"], _fid(typ, f), k, np.nan if r is None else r))
        for key, m in s["masks"].items():
            m = np.asarray(m, bool)
            bits = np.zeros(WIDTH, bool)
            bits[:len(m)] = m
            mask_at.append((s["i"], -1 if key == "token" else FID[key]))
            mask_bits.append(bits)
    first = samples[0]["open_rows"]
    assert not first, "position 1 follows BEGIN: no open part"
    last = samples[-1]
    arrays = {"target": s0["target"], "states": np.stack(states),
              "parts": np.asarray(last["parts"], np.float32), "parents": np.asarray(last["parents"], np.int64),
              "open": np.stack([s["open"] for s in samples]).astype(np.float32),
              "palette": s0["palette"].astype(np.float32),
              "rows": np.asarray(rows, np.float64), "mask_at": np.asarray(mask_at, np.int64),
              "mask_bits": np.stack(mask_bits)}
    rec = {"n_positions": len(samples), "n_parts": s0["n_parts"], "pal_n": s0["pal_n"], "budget": s0["budget"],
           "logd": s0["logd"], "state_parts": sorted(state_of, key=state_of.get), "tokens": len(tokens)}
    return rec, arrays


def unpack(rec, arrays):
    """The samples of one program from its record (open_rows rebuilt from the rows: the open part's tokens so far)."""
    rows = {}
    for i, fid, k, r in arrays["rows"]:
        typ, f = FIELDS[int(fid)]
        rows.setdefault(int(i), []).append((f, int(k), None if math.isnan(r) else float(r)))
    masks = {}
    for (i, fid), bits in zip(arrays["mask_at"], arrays["mask_bits"]):
        masks.setdefault(int(i), []).append((int(fid), bits))
    state_idx = {n: j for j, n in enumerate(rec["state_parts"])}
    out, part_start, n_posed = [], None, 0
    for j in range(rec["n_positions"]):
        i = j + 1
        prev = F.TYPES[rows[i - 1][0][1]] if i - 1 in rows else "BEGIN"
        if prev == "PART":
            part_start = i - 1
        if prev == "POSE":
            n_posed += 1
            part_start = None
        typ = F.TYPES[rows[i][0][1]]
        m = {}
        for fid, bits in masks.get(i, []):
            if fid == -1:
                m["token"] = bits[:len(F.TYPES)]
            else:
                ty, key = FIELDS[fid]
                n = next(n for t_, k_, n, _, _ in F.head_specs() if (t_, k_) == (ty, key))
                m[(ty, key)] = bits[:n]
        out.append({
            "i": i, "parts": arrays["parts"][:n_posed], "parents": arrays["parents"][:n_posed],
            "open": arrays["open"][j], "open_rows": [] if part_start is None else [rows[x] for x in range(part_start, i)],
            "state": arrays["states"][state_idx[n_posed]], "target": arrays["target"], "palette": arrays["palette"],
            "pal_n": rec["pal_n"], "budget": rec["budget"], "logd": rec["logd"], "y": rows[i], "masks": m,
            "first": i == 1, "n_parts": rec["n_parts"]})
        assert typ == F.TYPES[out[-1]["y"][0][1]]
    return out
