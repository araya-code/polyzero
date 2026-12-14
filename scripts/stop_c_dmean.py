"""STOP C D_mean (D47 (2)): mean decisions (= codec tokens, len(encode)) per program over the gate budget mix
tiny 20 / small 20 / medium 8, on the pilot generators' yielded programs + the 7 (never H1/H2). Primary = as
pre-registered (all yielded programs); sensitivity: de-duplicated by program sha256 (D49 condition 1).
Prints the bar = B K D_mean / (share 89.4 s) at share 5/10/20 %, B 8, K 16."""
import hashlib, json, statistics, sys
from collections import defaultdict
from pathlib import Path
from polyzero import ir
from polyzero.config import load_config
from polyzero.gen import generate
from polyzero.model.actions import encode

MIX, B, K, WALL = {"tiny": 20, "small": 20, "medium": 8}, 8, 16, 89.4


def d_mean(by_budget):
    return sum(MIX[b] * statistics.mean(by_budget[b]) for b in MIX) / sum(MIX.values())


def main(rows_path):
    cfg = load_config()
    raw, dedup, seen, kinds = defaultdict(list), defaultdict(list), set(), defaultdict(lambda: defaultdict(list))
    for r in map(json.loads, open(rows_path)):
        if not (r.get("codec") or {}).get("ok"):
            continue
        n = r["codec"]["tokens"]
        raw[r["budget"]].append(n)
        kinds[r["kind"]][r["budget"]].append(n)
        h = hashlib.sha256(json.dumps(encode(generate(r["kind"], r["budget"], r["preset"], r["seed"], cfg), cfg),
                                      sort_keys=True).encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            dedup[r["budget"]].append(n)
    for p in sorted(Path("examples").glob("*.yaml")):
        prog = ir.load(p)
        n = len(encode(prog, cfg))
        raw[prog.budget].append(n)
        dedup[prog.budget].append(n)
    for label, pool in (("primary (all yielded + the 7)", raw), ("de-duplicated by token sha256", dedup)):
        d = d_mean(pool)
        print(f"{label}: n " + ", ".join(f"{b} {len(pool[b])} mean {statistics.mean(pool[b]):.1f}" for b in MIX)
              + f" -> D_mean {d:.2f}")
        print("   bar (valued leaves/s, CPU-4): " + ", ".join(f"share {s:.0%} {B * K * d / (s * WALL):.0f}/s" for s in (0.05, 0.10, 0.20)))
    for k, pool in sorted(kinds.items()):
        print(f"  {k:15s} " + ", ".join(f"{b} {statistics.mean(v):.1f}" for b, v in sorted(pool.items())))


if __name__ == "__main__":
    main(sys.argv[1])
