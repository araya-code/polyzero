"""H1 step (2) check: CPU-4 slow-6 vs the counted CPU-16 rows: no CLOCK, same reach/ID, |dIoU| <= .005; program hash
equality reported (thread-count variance is allowed, D43(6)(T)). Reads only the allowed fields + sha256 of programs."""
import hashlib, json, sys
from pathlib import Path
O = Path("out/h1_gate")
def load(d):
    return {r["name"]: r for r in map(json.loads, (d / "results.jsonl").open())}
base = load(O / "cpu16_s0")
for d in sys.argv[1:]:
    base.update(load(Path(d)))
srcdir = {}
c4 = load(O / "cpu4_slow6")
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
bad = []
for n, r in c4.items():
    g = base[n]
    di = r["iou"] - g["iou"]
    same = h(O / "cpu4_slow6" / "progs" / f"{n}.yaml") == h(O / "cpu16_s0" / "progs" / f"{n}.yaml")
    ok = not r["clock"] and r["reach"] == g["reach"] and r["identified"] == g["identified"] and abs(di) <= .005
    bad += [] if ok else [n]
    print(f"{n:28s} cpu4 {r['seconds']:6.1f}s clock {r['clock'] or '-'} reach {int(r['reach'])}/{int(g['reach'])} "
          f"id {int(r['identified'])}/{int(g['identified'])} dIoU {di:+.4f} same_prog {same} {'ok' if ok else 'BAD'}")
print(f"slow-6 rows {len(c4)} (need 6); bad {bad}")
