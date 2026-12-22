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

_HEADS = F.head_specs()
FIELDS = [("*", "token")] + [(ty, k) for ty, k, _, _, _ in _HEADS]
MASK_WIDTHS = [len(F.TYPES)] + [n for _, _, n, _, _ in _HEADS]
FID = {x: i for i, x in enumerate(FIELDS)}
WIDTH = 64
_ROW_DTYPE = np.dtype([("field", np.uint16), ("class", np.uint16), ("residual", np.float64)])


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


def index_positions(arrays):
    """Index a program and compact its resident arrays without changing the store format."""
    rows = arrays["rows"]
    starts = np.flatnonzero(rows[:, 1] == FID[("*", "token")])
    types = rows[starts, 2]
    is_part = types == F.TYPES.index("PART")
    is_pose = types == F.TYPES.index("POSE")
    n_posed = np.zeros(len(starts), dtype=np.int32)
    np.cumsum(is_pose[:-1], dtype=np.int32, out=n_posed[1:])
    # The last PART or POSE in the prefix tells whether an open part remains.
    positions = np.arange(len(starts), dtype=np.int32)
    last_boundary = np.full(len(starts), -1, dtype=np.int32)
    np.maximum.accumulate(np.where(is_part[:-1] | is_pose[:-1], positions[:-1], -1), out=last_boundary[1:])
    part_start = np.where((last_boundary >= 0) & is_part[last_boundary], last_boundary, -1).astype(np.int32)
    mask_positions = np.arange(1, len(starts) + 2, dtype=np.int32)
    # Position offsets replace the repeated position column. Residuals retain their full precision.
    compact_rows = np.empty(len(rows), dtype=_ROW_DTYPE)
    compact_rows["field"], compact_rows["class"], compact_rows["residual"] = rows[:, 1:].T
    # Multiple positions share open features. Compare bytes so even signed zeros are preserved.
    features = np.ascontiguousarray(arrays["open"])
    feature_bytes = features.view(np.dtype((np.void, features.dtype.itemsize * features.shape[1]))).ravel()
    _, unique, inverse = np.unique(feature_bytes, return_index=True, return_inverse=True)
    compact = {**arrays, "n_posed": n_posed, "part_start": part_start,
               "open": features[unique], "open_index": inverse.astype(np.int32),
               "rows": compact_rows, "row_offsets": np.append(starts, len(rows)).astype(np.int32),
               "mask_ids": arrays["mask_at"][:, 1].astype(np.int16),
               "mask_bits": np.packbits(arrays["mask_bits"], axis=1),
               "mask_offsets": np.searchsorted(arrays["mask_at"][:, 0], mask_positions).astype(np.int32)}
    del compact["mask_at"]
    return compact


def _rows_at(arrays, j):
    offsets = arrays["row_offsets"]
    return [(FIELDS[fid][1], k, None if math.isnan(r) else r)
            for fid, k, r in arrays["rows"][offsets[j]:offsets[j + 1]].tolist()]


def unpack_one(rec, arrays, j, *, canvases=None):
    """Rebuild position j as in unpack; canvases may be supplied separately from the resident arrays."""
    if not 0 <= j < rec["n_positions"]:
        raise IndexError(j)
    if canvases is None:
        canvases = arrays
    if "n_posed" not in arrays:
        arrays = index_positions(arrays)
    n_posed = int(arrays["n_posed"][j])
    part_start = arrays["part_start"][j]
    start, end = arrays["mask_offsets"][j:j + 2]
    masks = {}
    mask_bits = np.unpackbits(arrays["mask_bits"][start:end], axis=1).view(np.bool_)
    for fid, bits in zip(arrays["mask_ids"][start:end], mask_bits):
        key = "token" if fid == -1 else FIELDS[fid]
        width = len(F.TYPES) if fid == -1 else MASK_WIDTHS[fid]
        masks[key] = bits[:width]
    return {
        "i": j + 1, "parts": arrays["parts"][:n_posed], "parents": arrays["parents"][:n_posed],
        "open": arrays["open"][arrays["open_index"][j]],
        "open_rows": [] if part_start < 0 else [_rows_at(arrays, k) for k in range(part_start, j)],
        "state": canvases["states"][rec["state_parts"].index(n_posed)], "target": canvases["target"],
        "palette": arrays["palette"], "pal_n": rec["pal_n"], "budget": rec["budget"], "logd": rec["logd"],
        "y": _rows_at(arrays, j), "masks": masks, "first": j == 0, "n_parts": rec["n_parts"],
    }
