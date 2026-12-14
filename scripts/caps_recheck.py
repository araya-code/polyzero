"""D44(11)(vii): caps re-check for a rebuilt reference (read-only).
  python scripts/caps_recheck.py out/ref_cpu16_stage [--at m1.8-gate] [--path docs/m1_8/ref_cpu16] [--cpu4 docs/m1_8/cpu4_union]
The D44(9) caps came from the CPU-4 union (top 6 by stage-E seconds + top 6 by final() seconds of the old reference).
Re-time on CPU-4 only the props that (a) joined those top-6 sets in the new reference or (b) are in the union and changed
their program (tie rows). Per budget tier: proposal = max(current, ceil5(2 x max seconds)) over the new CPU-16 rows and
the CPU-4 union rows still valid (unchanged program); raise only. build.s_per_eval_cpu4: max CPU-4 s/eval of the clocked
stages (refine, final) of the valid union rows, rounded up to 0.01, vs the current value. Exit 1 if anything needs
re-timing or a raise (the step is then not done)."""
import argparse
import json
import math
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ref_compare import _sums, rows, show  # noqa: E402

KEYS = (("enum_calls", ("enum", "max_seconds")), ("final_calls", ("final_max_seconds",)))


def top_union(rs):
    def top(k):
        return sorted(rs, key=lambda key: -max([c["seconds"] for c in rs[key][k]] or [0]))[:6]
    return set(top("enum_calls")) | set(top("final_calls"))


def cpu4_rows(d):
    out = {}
    for s in ("m1v2", "examples"):
        p = Path(d) / s / "rows.jsonl"
        if p.exists():
            out.update(rows(p.read_text()))
    return out


def s_per_eval(r):
    out, prev = [], 0.0
    for st in r["stages"]:
        if st["stage"] in ("refine", "final") and st["evals"]:
            out.append((st["seconds"] - prev) / st["evals"])
        prev = st["seconds"]
    return max(out or [0.0])


def recheck(new_dir, at, path, cpu4_dir, cfg):
    new_dir = Path(new_dir)
    rn, ro = rows((new_dir / "rows.jsonl").read_text()), rows(show(at, f"{path}/rows.jsonl"))
    sn, so = _sums((new_dir / "SHA256SUMS").read_text()), _sums(show(at, f"{path}/SHA256SUMS"))
    c4 = cpu4_rows(cpu4_dir)
    union = set(c4)
    file = lambda k: f"{k[0]}_s{k[1]}.yaml"  # noqa: E731
    changed = sorted(k for k in union if sn.get(file(k)) != so.get(file(k)))
    joined = sorted(top_union(rn) - union)
    valid = [c4[k] for k in union if k not in changed]
    lines = [f"old union {len(union)} (= old top-6 sets: {top_union(ro) == union}); joined the top-6 sets {joined}; "
             f"union rows with a changed program {changed}"]
    raise_ = []
    for calls, key in KEYS:
        cur = cfg["refine"]
        for part in key:
            cur = cur[part]
        name = "refine." + ".".join(key)
        for tier, c in cur.items():
            sec = [(x["seconds"], f"{r['name']} s{r['seed']} cpu16") for r in rn.values() for x in r[calls]
                   if x["budget"] == tier]
            sec += [(x["seconds"], f"{r['name']} s{r['seed']} cpu4") for r in valid for x in r[calls]
                    if x["budget"] == tier]
            if not sec:
                lines.append(f"  {name}.{tier}: no calls (current {c})")
                continue
            top = max(sec)
            prop = max(c, 5 * math.ceil(2 * top[0] / 5))
            lines.append(f"  {name}.{tier}: max {top[0]} s ({top[1]}), current {c}, proposed {prop:g}"
                         + ("  RAISE" if prop > c else ""))
            if prop > c:
                raise_.append(f"{name}.{tier}")
    spe = max([(s_per_eval(r), f"{r['name']} s{r['seed']}") for r in valid] or [(0.0, None)])
    cur = cfg["build"]["s_per_eval_cpu4"]
    need = math.ceil(round(spe[0], 6) * 100) / 100
    lines.append(f"  build.s_per_eval_cpu4: CPU-4 max {spe[0]:.3f} ({spe[1]}) -> {need:.2f}, current {cur}"
                 + ("  RAISE" if need > cur else ""))
    if need > cur:
        raise_.append("build.s_per_eval_cpu4")
    retime = sorted(set(joined) | set(changed))
    ok = not retime and not raise_
    lines.append(f"re-time on CPU-4: {[f'{k[0]} s{k[1]}' for k in retime]}; raise {raise_}")
    lines.append("CAPS OK (D44(11)(vii))" if ok else "CAPS STEP OPEN: re-time / raise first (D44(11)(vii))")
    return ok, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("--at", default="m1.8-gate")
    ap.add_argument("--path", default="docs/m1_8/ref_cpu16")
    ap.add_argument("--cpu4", default="docs/m1_8/cpu4_union")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "polyzero/configs/default.yaml").read_text(encoding="utf-8"))
    ok, lines = recheck(a.new, a.at, a.path, ROOT / a.cpu4, cfg)
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
