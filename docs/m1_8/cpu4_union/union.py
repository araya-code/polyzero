"""D44(7)/D43 amendment 1(iii): union of the top 6 by stage-E seconds and the top 6 by final() seconds over the 66
reference rows; writes 2 job lists (largest wall first, alternating)."""
import json
rows = [json.loads(l) | {"set": s} for s in ("m1v2", "examples")
        for l in open(f"out/linux16_ref/{s}/rows.jsonl") if l.strip()]
top = lambda k: sorted(rows, key=lambda r: -max([c["seconds"] for c in r[k]] or [0]))[:6]
u = {(r["set"], r["name"], r["seed"]) for r in top("enum_calls") + top("final_calls")}
u = sorted(u, key=lambda k: -next(r["wall"] for r in rows if (r["set"], r["name"], r["seed"]) == k))
jobs = [[], []]
for i, k in enumerate(u):
    jobs[i % 2].append(k)
for j, js in enumerate(jobs):
    open(f"out/linux_cpu4_union/job{j}.txt", "w").write("".join(f"{s} {n} {sd}\n" for s, n, sd in js))
print(len(u), "props:", u)
