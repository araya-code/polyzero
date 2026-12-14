"""D42(6) prune bar check: rows from the prune runs vs M1.7 gpu_s0 and wip/m1.8-next (pre-prune)."""
import json, sys
m17 = {r["name"]: r for r in json.load(open("docs/m1_gate/gpu_s0.json"))["props"]}
nxt = {r["name"]: r for r in json.load(open("docs/m1_gate/m18_next_cpu4_s0.json"))["props"]}
rows = {}
for f in ["docs/m1_8/prune_cpu4.jsonl"]:
    try:
        for l in open(f):
            r = json.loads(l)
            rows[(r["name"], r["seed"])] = r
    except FileNotFoundError:
        pass
T = 0.85
props = [n for n in m17 if (n, 0) in rows]
print(f"45 props done: {len(props)}/45")
reach = reach_next = 0
ious, ious_next, ratios, ratios_next, drops = [], [], [], [], []
for n in props:
    r, a, b = rows[(n, 0)], m17[n], nxt[n]
    reached = r["iou"] >= T and not r["failures"]
    if a["tier"] <= 2:
        reach += reached
        reach_next += b["reach"]
    d17 = r["iou"] - a["iou"]
    ious.append(r["iou"]); ious_next.append(b["iou"])
    ratios.append(r["part_ratio"]); ratios_next.append(b["part_ratio"])
    flag = " DROP>.03" if d17 < -0.03 else ""
    print(f"{n:24s} t{a['tier']} iou {r['iou']:.4f} m17 {a['iou']:.4f} ({d17:+.4f}) next {b['iou']:.4f} ({r['iou']-b['iou']:+.4f}) "
          f"parts {r['parts']:2d} (next {b['parts']:2d}) ratio {r['part_ratio']:.2f}/{b['part_ratio']:.2f} id {r.get('identified')} "
          f"pruned {r['final_pruned']} clock {r['clock']}{flag}")
    if d17 < -0.03:
        drops.append(n)
k = len(props)
if k:
    print(f"t1+2 reach {reach} (next {reach_next} on the same props) | mean iou {sum(ious)/k:.4f} (next {sum(ious_next)/k:.4f}) | "
          f"mean part ratio {sum(ratios)/k:.3f} (next {sum(ratios_next)/k:.3f}) | drops > .03 vs M1.7: {drops}")
    print("identified t1+2:", sum(1 for n in props if m17[n]["tier"] <= 2 and rows[(n, 0)].get("identified")))
floors = {"barrel": 0.936, "crate": 0.968, "street_lamp": 0.880, "sword": 0.950, "table": 0.950, "watchtower": 0.940, "well": 0.873}
for s in (0, 1, 2):
    line = []
    for e, fl in floors.items():
        r = rows.get((e, s))
        line.append(f"{e} {r['iou']:.4f}{' BELOW' if r['iou'] < fl else ''} p{r['parts']}" if r else f"{e} -")
    print(f"examples s{s}: " + ", ".join(line))
