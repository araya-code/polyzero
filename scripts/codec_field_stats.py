"""actions_v1 field table evidence (step-7 review Q1, "what to freeze"): corpus statistics of every codec field.

Seen sets only (R7): the 45, the 7 and the registered generator kinds (codec_bakeoff.sources; h1/h2 refused).
Per field: distinct raw values (categorical classes), min / max, and the share of binned values outside the bin range
(clipped: the bin sits at an edge and |residual| > half a step, so bins-only decode loses it). Also parts per program,
palette size, face / edge selectors (ring_N maximum) and radial angles (categorical iff <= 16 distinct values).
Single process: it encodes only (no judge).
"""
import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def size_lo(m):
    """D54 size-range floor: half the pooled minimum size / D, rounded down to one significant digit, within
    [0.0005, 0.005] (the length floor .. the draft floor)."""
    x = 0.5 * m
    e = math.floor(math.log10(x))
    return round(min(0.005, max(0.0005, math.floor(x / 10 ** e) * 10 ** e)), 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="", help="comma-separated generator kinds; empty = every registered kind")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--translate-bins", type=int, default=2048)
    ap.add_argument("--size-bins", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from codec_bakeoff import _load, sources
    from polyzero.config import load_config
    from polyzero.gen import registry
    from polyzero.model import actions as A
    cfg = load_config()
    kinds = [k for k in a.kinds.split(",") if k] or sorted(registry())
    c = {"translate_bins": a.translate_bins, "size_bins": a.size_bins}
    raw = defaultdict(Counter)        # field -> value -> count
    clip = defaultdict(lambda: [0, 0])  # field -> [clipped, total]
    fails, parts, palette = Counter(), Counter(), Counter()
    size_min = math.inf  # smallest prim size / D (D54 size-range rule)
    t0 = time.time()
    srcs = sources(kinds, a.seeds)
    for n, (name, src) in enumerate(srcs):
        try:
            for w in ("world", "parent"):
                cw = {**c, "pose_frame": w}
                tok = A.encode(_load(src, cfg), cfg, c=cw)
                q = A.Q(tok[0]["D"], cw)
                cc = q.c
                lin_half = (cc["translate_range"][1] - cc["translate_range"][0]) * q.d / (cc["translate_bins"] - 1) / 2

                def lin(field, kr):
                    for k, r in kr:
                        clip[field][0] += (k in (0, cc["translate_bins"] - 1)) and abs(r) > lin_half * (1 + 1e-9)
                        clip[field][1] += 1

                def log(field, kr, key):
                    half = (math.log(cc[f"{key}_range"][1]) - math.log(cc[f"{key}_range"][0])) / (cc[f"{key}_bins"] - 1) / 2
                    for k, r in kr:
                        clip[field][0] += (k in (0, cc[f"{key}_bins"] - 1)) and abs(r) > half * (1 + 1e-9)
                        clip[field][1] += 1

                if w == "parent":
                    lin("POSE.translate[parent]", [x for t in tok if t["t"] == "POSE" for x in t["translate"]])
                    continue
                lin("POSE.translate[world]", [x for t in tok if t["t"] == "POSE" for x in t["translate"]])
                parts[sum(t["t"] == "PART" for t in tok)] += 1
                palette[len(tok[0]["palette"])] += 1
                for t in tok:
                    if t["t"] == "PART":
                        raw["PART.colour"][t["colour"]] += 1
                        raw["PART.mirror"][json.dumps(t["mirror"])] += 1
                    elif t["t"] == "PRIM":
                        raw["PRIM.type"][t["type"]] += 1
                        for k, v in t.items():
                            if k not in ("t", "type", "size"):
                                raw[f"PRIM.{t['type']}.{k}"][json.dumps(v)] += 1
                        log("PRIM.size", t["size"], "size")
                        size_min = min(size_min, min(q.unlog(k, r, cc["size_bins"], cc["size_range"]) / q.d
                                                     for k, r in t["size"]))
                    elif t["t"] == "PRE":
                        lin("PRE.translate", t["translate"])
                    elif t["t"] == "ARRAY":
                        raw["ARRAY.mode"][t["mode"]] += 1
                        raw[f"ARRAY.{t['mode']}.count"][t["count"]] += 1
                        if t["mode"] == "radial":
                            raw["ARRAY.radial.axis"][t["axis"]] += 1
                            raw["ARRAY.radial.angle"][t["angle"]] += 1
                        else:
                            lin("ARRAY.linear.offset", t["offset"])
                    elif t["t"] == "MIRROR_OP":
                        raw["MIRROR_OP.axis"][t["axis"]] += 1
                    elif t["t"] == "OP":
                        raw["OP.kind"][t["kind"]] += 1
                        for k in ("axis", "faces", "edges", "segments", "mode"):
                            if k in t:
                                raw[f"OP.{t['kind']}.{k}"][json.dumps(t[k])] += 1
                        for k in ("width", "distance", "inset"):
                            if t.get(k):
                                log(f"OP.{t['kind']}.{k}", [t[k]["bin"]], "length")
                                raw[f"OP.{t['kind']}.{k}.sign"][t[k]["sign"]] += 1
        except ValueError as e:
            fails[str(e).split(":")[-1].strip()[:80]] += 1
        if n % 200 == 0:
            print(f"{n}/{len(srcs)} {time.time() - t0:.0f}s", flush=True)
    radial = raw.get("ARRAY.radial.angle", Counter())
    edges = Counter()
    for v, m in raw.items():
        if v.endswith(".edges"):
            edges.update({json.loads(x): y for x, y in m.items()})
    rings = [int(e.split("_")[1]) for e in edges if str(e).startswith("ring_")]
    s = {"programs": len(srcs), "kinds": kinds, "seeds": a.seeds, "codec": c, "encode_failures": dict(fails),
         "parts_per_program": dict(sorted(parts.items())), "parts_max": max(parts) if parts else 0,
         "palette_sizes": dict(sorted(palette.items())),
         "clipped": {f: {"clipped": x, "total": n, "share": round(x / n, 6) if n else 0} for f, (x, n) in sorted(clip.items())},
         "raw": {f: {"distinct": len(m), "values": dict(sorted(m.items(), key=lambda kv: str(kv[0]))) if len(m) <= 64 else None,
                     "min": min(m, key=lambda v: (isinstance(v, str), v)), "max": max(m, key=lambda v: (isinstance(v, str), v))}
                 for f, m in sorted(raw.items())},
         "radial_angle_categorical": len(radial) <= 16, "size_min_ratio": size_min,
         "size_lo_rule": size_lo(size_min), "ring_N_max": max(rings) if rings else None,
         "wall_s": round(time.time() - t0)}
    Path(a.out).write_text(json.dumps(s, indent=1, sort_keys=True, default=str))
    print(json.dumps({k: s[k] for k in ("programs", "encode_failures", "parts_max", "radial_angle_categorical", "size_lo_rule",
                                        "ring_N_max", "wall_s")}, default=str))


if __name__ == "__main__":
    main()
