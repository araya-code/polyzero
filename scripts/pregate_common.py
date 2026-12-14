"""Shared by scripts/pregate.py and scripts/pregate_check.py (D43): one definition of the rebuild3 selection
and of program byte-identity, so the driver and the check cannot disagree."""
from pathlib import Path


def rebuild3_names(rows):
    """D43 3(c): the slowest tier 1+2 prop, 43_burger and the fastest tier-1 prop of the gpu45 rows.
    Distinct names, in that order; if the burger is also the slowest t1+2 prop, the second slowest t1+2
    prop takes its place, so there are always 3."""
    t12 = sorted((n for n in rows if rows[n]["tier"] <= 2), key=lambda n: -rows[n]["seconds"])
    t1 = sorted((n for n in rows if rows[n]["tier"] == 1), key=lambda n: rows[n]["seconds"])
    names = [t12[0], "43_burger"]
    if names[0] == "43_burger":
        names[0] = t12[1]
    names.append(next(n for n in t1 if n not in names))
    return names


def same_prog(a_path, b_path):
    """Byte-identical saved programs, line endings normalised (ir.save writes CRLF on Windows)."""
    a_path, b_path = Path(a_path), Path(b_path)
    if not (a_path.exists() and b_path.exists()):
        return False
    return a_path.read_bytes().replace(b"\r\n", b"\n") == b_path.read_bytes().replace(b"\r\n", b"\n")


# ---- D44(8): 3(b1) cross-OS portability rule (advisor 13 Dec; Arjun: Accept) ----
XO_IOU = 0.02    # max |dIoU| of a mismatching cross-OS row
XO_MEAN = 0.002  # max |mean dIoU| over every compared row


def xo_problems(xo):
    """The D44(8) rule, recomputed from cross_os per-row fields: (i) n_cmp > 0 and = n_cross; (ii) every mismatch keeps
    reach, identified (m1v2) and below_floor (examples), |dIoU| <= XO_IOU; (iii) |mean dIoU| <= XO_MEAN. [] = pass."""
    out = []
    if not xo.get("n_cmp") or xo.get("n_cmp") != xo.get("n_cross"):
        out.append(f"(i) n_cmp {xo.get('n_cmp')} vs n_cross {xo.get('n_cross')}")
    for m in xo.get("mismatches", []):
        k = f"{m.get('name')} s{m.get('seed')}"
        if m.get("reach_w") is None or m.get("reach_w") != m.get("reach_l"):
            out.append(f"(ii) {k}: reach {m.get('reach_w')} -> {m.get('reach_l')}")
        if m.get("set") == "m1v2" and (m.get("id_w") is None or m.get("id_w") != m.get("id_l")):
            out.append(f"(ii) {k}: identified {m.get('id_w')} -> {m.get('id_l')}")
        if m.get("set") == "examples" and (m.get("below_floor_w") is None or m.get("below_floor_w") != m.get("below_floor_l")):
            out.append(f"(ii) {k}: below_floor {m.get('below_floor_w')} -> {m.get('below_floor_l')}")
        if m.get("d") is None or abs(m["d"]) > XO_IOU + 1e-9:
            out.append(f"(ii) {k}: |dIoU| {m.get('d')} > {XO_IOU}")
    if xo.get("mean_d") is None or abs(xo["mean_d"]) > XO_MEAN + 1e-9:
        out.append(f"(iii) |mean dIoU| {xo.get('mean_d')} > {XO_MEAN}")
    return out


# ---- D44(8) Ruling 3: gate45 fail-fast on the 450 s trigger (D42(7)) ----
TRIGGER_S = 450


def first_three(ref_rows):
    """The 3 slowest tier 1+2 props of the reference (by lifted wall), built first by gate45."""
    t12 = [r for r in ref_rows if r.get("tier", 9) <= 2 and r.get("seed") == 0]
    return [r["name"] for r in sorted(t12, key=lambda r: -r["wall"])[:3]]


def over_trigger(gate_rows, names):
    """Rows among names whose real-caps seconds exceed TRIGGER_S (one attempt; a row over stands). A name with no row
    counts as a stop too (None): gate45 must not go on without the first three measured."""
    return {n: (gate_rows[n]["seconds"] if n in gate_rows else None) for n in names
            if n not in gate_rows or gate_rows[n]["seconds"] > TRIGGER_S}


# ---- D43(2) / D44(9): config keys that may differ between the reference commit and the tag ----
CAP_KEYS = ("refine.enum.max_seconds.", "refine.final_max_seconds.")  # prefixes: stage-E / final() caps
CAP_EXACT = ("build.s_per_eval_cpu4",)  # D44(9): the CPU-4 clock backstop (lifted in the reference)


def _flat(d, pre=""):
    o = {}
    for k, v in (d or {}).items():
        o.update(_flat(v, f"{pre}{k}.") if isinstance(v, dict) else {f"{pre}{k}": v})
    return o


def cap_changes(ref_cfg, tag_cfg):
    """(changed keys, not-allowed keys) between two config dicts: only cap keys may change, raise-only, numeric.
    None of them changes a clocks-lifted build, so the reference stays valid."""
    x, y = _flat(ref_cfg), _flat(tag_cfg)
    keys = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
    bad = [k for k in keys if not (k.startswith(CAP_KEYS) or k in CAP_EXACT)
           or not isinstance(x.get(k), (int, float)) or not isinstance(y.get(k), (int, float)) or y[k] < x[k]]
    return keys, bad
