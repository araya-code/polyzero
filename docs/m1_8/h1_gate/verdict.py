"""H1 verdict per checkpoint B (advisor 14 Dec, change 2). Reads only name/tier/iou/reach/identified/clock/seconds/
failures/export_ok of the counted rows; never programs, targets or sheets.
  python out/h1_gate/verdict.py [--retimed DIR ...]   (later dirs replace rows of the same name: D43(6) counted row)"""
import json, sys, math
from pathlib import Path
O = Path("out/h1_gate")
dirs = [O / "cpu16_s0"] + [Path(d) for d in sys.argv[1:] if not d.startswith("--")]
rows = {}
for d in dirs:
    for line in (d / "results.jsonl").open():
        r = json.loads(line)
        rows[r["name"]] = {k: r.get(k) for k in ("name", "tier", "iou", "reach", "identified", "clock", "seconds",
                                                  "failures", "export_ok")} | {"src": d.name}
gate = [r for r in rows.values() if r["tier"] in (1, 2)]
n = len(gate)
reach = sum(bool(r["reach"]) for r in gate); ident = sum(bool(r["identified"]) for r in gate)
broken = [r["name"] for r in gate if r["failures"] or r["export_ok"] is not True]
clock = [r["name"] for r in gate if r["clock"]]
slow = [r["name"] for r in gate if r["seconds"] > 600]
for r in sorted(gate, key=lambda r: -r["seconds"]):
    print(f'{r["name"]:28s} t{r["tier"]} iou {r["iou"]:.4f} reach {int(bool(r["reach"]))} id {int(bool(r["identified"]))} '
          f'{r["seconds"]:6.1f}s clock {r["clock"] or "-"} fail {r["failures"] or "-"} export {r["export_ok"]} [{r["src"]}]')
print(f"counted rows {n} (need 32); reach {reach} (M1.8 >= 29, D11 >= {math.ceil(.8 * n)}); identified {ident} (>= 29); "
      f"broken {broken}; CLOCK {clock}; > 600 s {slow}")
if n != 32:
    v = "INCOMPLETE"
elif reach < math.ceil(.8 * n) or ident < 29 or broken:
    v = "KILL (D11)"
elif reach < 29:
    v = "M1.8 FAIL (not KILL)"
elif clock or slow:
    v = "FAIL-time / D43(6) path pending"
else:
    v = "PASS pending CPU-4 slow-6 (no CLOCK, same reach/ID, IoU +-.005)"
print("VERDICT (step 1):", v)
