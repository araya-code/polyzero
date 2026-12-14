"""Post-C report (D43 amendment 1(i)): the 45 s0 on the native Linux GPU vs the CPU-16 reference docs/m1_8/ref_cpu16.
Report only; never a gate reference."""
import hashlib, json, statistics
from pathlib import Path
ref = {r["name"]: r for r in map(json.loads, open("docs/m1_8/ref_cpu16/rows.jsonl")) if r["set"] == "m1v2" and r["seed"] == 0}
gpu = {r["name"]: r for r in map(json.loads, open("out/post_c/gpu_s0/results.jsonl"))}
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
same, diffs, rows = 0, [], []
for n in sorted(gpu):
    g, r = gpu[n], ref.get(n)
    if r is None:
        continue
    sp = h(Path("out/post_c/gpu_s0/progs") / f"{n}.yaml") == h(Path("docs/m1_8/ref_cpu16/progs") / f"{n}_s0.yaml")
    same += sp
    d = round(g["iou"] - r["iou"], 4)
    diffs.append(d)
    flag = "" if sp else "  DIFF"
    print(f"{n:26s} t{g['tier']} gpu {g['iou']:.4f}/{g['parts']}p/{g['evals']}e {g['seconds']:6.1f}s  ref {r['iou']:.4f}/{r['parts']}p/{r['evals']}e {r['wall']:6.1f}s"
          f"  d {d:+.4f} reach {int(r['reach'])}->{int(g['reach'])} id {int(r['identified'])}->{int(g['identified'])}"
          f"{' CLOCK ' + ','.join(g['clock']) if g['clock'] else ''}{flag}")
n = len(diffs)
print(f"\n{n} compared; byte-identical programs {same}/{n}; mean dIoU {statistics.mean(diffs):+.5f}, max |d| {max(map(abs, diffs)):.4f}")
t12 = [gpu[k] for k in gpu if gpu[k]["tier"] in (1, 2)]
print(f"GPU t1+2: reach {sum(r['reach'] for r in t12)}/{len(t12)}, identified {sum(r['identified'] for r in t12)}/{len(t12)}, "
      f"max wall {max(r['seconds'] for r in t12):.1f} s, CLOCK {[r['name'] for r in gpu.values() if r['clock']]}")
c = gpu.get("34_candelabra")
if c:
    print(f"amendment 1(i): Linux GPU candelabra {c['iou']:.4f} / {c['parts']} parts / {c['evals']} evals "
          f"(Windows GPU .9304/14/4520; CPU reference {ref['34_candelabra']['iou']:.4f}/{ref['34_candelabra']['parts']}/{ref['34_candelabra']['evals']})")
