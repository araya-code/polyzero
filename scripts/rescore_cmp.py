"""Rescore proof (D45, reused for D48(2)): rescored rows vs the original rows. Any difference in a score/reach/identify field = FAIL."""
import json, sys
KEYS = ("iou", "reach", "identified", "runner_up", "margin", "failures", "identified_own_set", "runner_up_own_set",
        "margin_own_set", "parts", "tris", "part_ratio", "colour_iou", "d_ratio")
a = {r["name"]: r for r in map(json.loads, open(sys.argv[1]))}
b = {r["name"]: r for r in map(json.loads, open(sys.argv[2]))}
bad = [f"{n}.{k}: {a[n].get(k)} -> {b[n].get(k)}" for n in sorted(a) for k in KEYS if n in b and a[n].get(k) != b[n].get(k)]
miss = sorted(set(a) ^ set(b))
print(f"{sys.argv[3]}: rows {len(a)} vs {len(b)}, missing {miss}, field differences {len(bad)} -> {'PASS' if not bad and not miss else 'FAIL'}")
for x in bad[:20]:
    print("  ", x)
