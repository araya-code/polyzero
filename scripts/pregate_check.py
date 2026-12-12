"""D42(7) + D43 pre-gate check (read-only): reads the outputs of scripts/pregate.py and prints every condition.

  python scripts/pregate_check.py [OUT] [--tag m1.8-gate]      (default out/m18_pregate; exit 1 = NOT READY)

Gate device = Windows CPU, GPU hidden, 16 threads (D43 amendment 1). Conditions: D42(3) guard on the 45 gate s0 vs
M1.7 docs/m1_gate/gpu_s0.json (no prop drops > .03, mean >= .891, t1+2 reach >= 26); no CLOCK; every gate + export;
t1+2 wall <= 450 s (else stop, D42(7) / D43 amendment 1 (iv)); D42(5) no kept start with start-refine passed=False
(the 45 and the 7); the 7 examples s0-2 on the gate device all PASS, no BELOW-FLOOR, no CLOCK; 3(b) WSL CPU-4 s0 =
gate s0 on the 7 (IoU +-.001, same evals and parts); CPU-4 rerun of the 6 slowest with the real caps: same reach/ID,
IoU +-.005, no CLOCK. D43 provenance: every row on the tag's commit, clean tree, gate logs Windows + cuda False +
threads 16 + device=cpu, CPU-4 logs WSL + cuda False + threads 4, every pregate header on the tag, clean, idle=yes.
3(a) gate device = the WSL CPU-4 dev rows (docs/m1_8/prune_cpu4.jsonl) on every clock-free dev row (same evals and
parts, IoU +-.0005); 3(c) rebuild3 programs byte-identical to gate45's with the same evals. Reported: byte-identity
CPU-4 vs gate, tris > 500 (outside the s_per_eval_cpu4 range, D40(1)), ms/eval (> 2x tier median: load), input sha256.
"""
import argparse
import hashlib
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pregate_common import rebuild3_names, same_prog  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default="out/m18_pregate")
ap.add_argument("--tag", default="m1.8-gate")
a = ap.parse_args()
OUT = ROOT / a.out
EPS = 1e-9
problems, inputs = [], {}


def read(path):
    if not path.exists():
        return ""
    data = path.read_bytes()
    inputs[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()[:16]
    return data.decode("utf-8", errors="replace")


def rows(path):
    d = {}
    for line in read(path).splitlines():
        if line.strip():
            r = json.loads(line)
            d[r["name"]] = r
    return d


def check(ok, text):
    print(("  ok    " if ok else "  FAIL  ") + text)
    if not ok:
        problems.append(text)


def headers(log, windows):
    """D43(4)/(1): every '# pregate' header in a timing log (resumes append more) carries the tag, a clean tree,
    an idle note starting with 'yes' and the right host (Windows for GPU steps, WSL for CPU-4 steps)."""
    hs = [l for l in read(OUT / log).splitlines() if l.startswith("# pregate ")]
    bad = [h[:200] for h in hs if f"tag={a.tag} " not in h or "dirty=False" not in h or " idle=yes" not in h
           or (("host=Windows" not in h or "device=cpu threads=16 cuda=False" not in h) if windows
               else ("microsoft" not in h.lower() or "threads=4 cuda=False" not in h))]
    check(bool(hs) and not bad, f"{log}: {len(hs)} pregate header(s) on tag, clean, idle=yes, "
                                f"{'Windows' if windows else 'WSL'} host; bad: {bad}")


def commit_line(log):
    c = next((l.split()[2:] for l in read(OUT / log).splitlines() if l.startswith("# commit ")), None)
    check(bool(c) and c[0] == tag_sha and "DIRTY" not in c, f"{log}: # commit {c} = tag {tag_sha[:10]}, not DIRTY")


tag_sha = subprocess.run(["git", "rev-list", "-n", "1", a.tag], cwd=ROOT, capture_output=True, text=True).stdout.strip()
m17 = {r["name"]: r for r in json.loads(read(ROOT / "docs/m1_gate/gpu_s0.json"))["props"]}
dev = {}
for line in read(ROOT / "docs/m1_8/prune_cpu4.jsonl").splitlines():
    r = json.loads(line)
    dev[(r["name"], r["seed"])] = r

# ---------------------------------------------------------------- the 45, gate device s0
gate = rows(OUT / "gate_s0/results.jsonl")
print(f"== the 45, gate device s0 ({len(gate)}/45 rows) ==")
check(len(gate) == 45, f"all 45 built ({len(gate)})")
res = json.loads(read(OUT / "gate_s0/results.json") or "{}")
mach = res.get("machine", {})
check(bool(tag_sha) and all(r.get("commit") == tag_sha for r in gate.values()),
      f"every row on tag {a.tag} ({tag_sha[:10]}): {sorted({(r.get('commit') or '')[:10] for r in gate.values()})}")
check(mach.get("dirty") is False and mach.get("gpu") is None, f"results.json: clean tree, no GPU visible (gpu {mach.get('gpu')}, dirty {mach.get('dirty')})")
env45 = str(mach.get("env"))
check("Windows" in env45 and "cuda False" in env45 and "threads 16" in env45, f"gate45 env Windows, cuda False, threads 16: {env45}")
headers("gate_s0.log", windows=True)
t12 = [n for n in gate if gate[n]["tier"] <= 2]
reach = sum(gate[n]["reach"] and not gate[n]["failures"] for n in t12)
ident = sum(gate[n]["identified"] for n in t12)
mean = sum(r["iou"] for r in gate.values()) / max(len(gate), 1)
drops = {n: round(gate[n]["iou"] - m17[n]["iou"], 4) for n in gate if gate[n]["iou"] - m17[n]["iou"] < -0.03 - EPS}
check(reach >= 26, f"t1+2 reach {reach}/{len(t12)} (>= 26; the CPU-4 dev run had 30)")
print(f"        t1+2 identified {ident}/{len(t12)} (dev run 32)")
check(mean >= 0.891, f"mean IoU {mean:.4f} (>= .891)")
check(not drops, f"no prop drops > .03 vs M1.7: {drops}")
check(not any(r["failures"] for r in gate.values()), f"every full gate: {[n for n, r in gate.items() if r['failures']]}")
check(all(r.get("export_ok") is True for r in gate.values()), f"every Blender export ok: {[n for n, r in gate.items() if r.get('export_ok') is not True]}")
check(not any(r["clock"] for r in gate.values()), f"no CLOCK: {({n: r['clock'] for n, r in gate.items() if r['clock']})}")
slow = {n: gate[n]["seconds"] for n in t12 if gate[n]["seconds"] > 450}
check(not slow, f"t1+2 max wall {max((gate[n]['seconds'] for n in t12), default=0):.0f} s; > 450 s: {slow}")
bad = [n for n, r in gate.items() if r.get("start_kept") and r.get("start_refine_passed") is False]
check(not bad, f"no kept start ends its start refine with passed=False: {bad}")
# D43 3(a): gate device = WSL CPU-4 dev rows (no dev CLOCK)
mism, n_cmp = {}, 0
for n, r in gate.items():
    d = dev.get((n, 0))
    if d is None or d["clock"]:
        continue
    n_cmp += 1
    if d["evals"] != r["evals"] or d["parts"] != r["parts"] or abs(d["iou"] - r["iou"]) > 0.0005 + EPS:
        mism[n] = (r["iou"], d["iou"], r["evals"], d["evals"], r["parts"], d["parts"])
check(n_cmp == 37 and not mism, f"D43 3(a) gate = WSL CPU-4 dev rows on {n_cmp} clock-free props (iou, dev, evals, dev, parts, dev): {mism}")
tris = {n: r["tris"] for n, r in gate.items() if r.get("tris", 0) > 500}
print(f"        tris > 500 (outside the s_per_eval_cpu4 range, D40(1); report): {tris}")
by_tier = {}
for n, r in gate.items():
    by_tier.setdefault(r["tier"], []).append(1000 * r["seconds"] / max(r["evals"], 1))
med = {t: statistics.median(v) for t, v in by_tier.items()}
load = {n: round(1000 * r["seconds"] / max(r["evals"], 1)) for n, r in gate.items()
        if 1000 * r["seconds"] / max(r["evals"], 1) > 2 * med[r["tier"]]}
print(f"        ms/eval median by tier {({t: round(v) for t, v in med.items()})}; > 2x median (load?): {load}")
ratio = [r["part_ratio"] for r in gate.values() if "part_ratio" in r]
print(f"        mean part ratio {sum(ratio) / max(len(ratio), 1):.3f} (dev run 1.548); pruned parts "
      f"{sum(r.get('final_pruned', 0) for r in gate.values())}; prune evals max "
      f"{max((r.get('final_prune_evals') or 0 for r in gate.values()), default=0)}, prune seconds max "
      f"{max((r.get('final_prune_seconds') or 0 for r in gate.values()), default=0)}")

# ---------------------------------------------------------------- D43 3(c) rebuild with clocks lifted
rb = rows(OUT / "rebuild3/results.jsonl")
want = rebuild3_names(gate) if len(gate) == 45 else []
print(f"== D43 3(c) rebuild3, clocks lifted ({len(rb)}/3) ==")
check(bool(want) and set(rb) == set(want), f"rebuilds {sorted(rb)} = expected {want}")
renv = str(json.loads(read(OUT / "rebuild3/results.json") or "{}").get("machine", {}).get("env"))
check("Windows" in renv and "cuda False" in renv and "threads 16" in renv, f"rebuild3 env Windows, cuda False, threads 16: {renv}")
headers("rebuild3.log", windows=True)
for n, r in rb.items():
    check(r.get("clocks_lifted") is True and not r["clock"] and r.get("commit") == tag_sha
          and r["evals"] == gate.get(n, {}).get("evals")
          and same_prog(OUT / "rebuild3/progs" / f"{n}.yaml", OUT / "gate_s0/progs" / f"{n}.yaml"),
          f"{n}: clocks lifted, on tag, byte-identical program, evals {r['evals']} vs {gate.get(n, {}).get('evals')}")

# ---------------------------------------------------------------- the 7 examples
LINE = re.compile(r"^(\w+)\s+s(\d) IoU ([\d.]+) (PASS|FAIL)(.*?) parts\s+(\d+).*?evals\s+(\d+)/")


def examples(path):
    d, head = {}, ""
    for line in read(path).splitlines():
        if line.startswith("# python"):
            head = line
        m = LINE.match(line)
        if m:
            d[(m[1], int(m[2]))] = {"iou": float(m[3]), "pass": m[4] == "PASS", "below": "BELOW-FLOOR" in line,
                                    "clock": "CLOCK" in line, "parts": int(m[6]), "evals": int(m[7]),
                                    "bad_start": "start kept" in line and "refine passed False" in line}
    return d, head


eg, head_g = examples(OUT / "examples_gate_s012.log")
print(f"== the 7 examples, gate device s0-2 ({len(eg)}/21) ==")
check(len(eg) == 21, f"21 builds ({len(eg)})")
check("Windows" in head_g and "cuda False" in head_g and "threads 16" in head_g, f"gate header: {head_g.strip()}")
commit_line("examples_gate_s012.log")
headers("examples_gate_s012.log", windows=True)
check(all(r["pass"] for r in eg.values()), f"all PASS: {[k for k, r in eg.items() if not r['pass']]}")
check(not any(r["below"] for r in eg.values()), f"no BELOW-FLOOR: {[k for k, r in eg.items() if r['below']]}")
check(not any(r["clock"] for r in eg.values()), f"no CLOCK: {[k for k, r in eg.items() if r['clock']]}")
check(not any(r["bad_start"] for r in eg.values()), f"D42(5) no kept start with refine passed False: {[k for k, r in eg.items() if r['bad_start']]}")
mism = {k: (r["iou"], dev[k]["iou"], r["evals"], dev[k]["evals"]) for k, r in eg.items() if k in dev and not dev[k]["clock"]
        and (dev[k]["evals"] != r["evals"] or dev[k]["parts"] != r["parts"] or abs(dev[k]["iou"] - r["iou"]) > 0.0005 + EPS)}
check(not mism, f"D43 3(a) gate = WSL CPU-4 dev rows on the 7 (printed IoU to 3 decimals): {mism}")
ec, head_c = examples(OUT / "examples_cpu4_s0.log")
print(f"== 3(b) WSL CPU-4 s0 = gate s0 on the 7 ({len(ec)}/7) ==")
check(len(ec) == 7, f"7 builds ({len(ec)})")
check("microsoft" in head_c.lower() and "cuda False" in head_c and "threads 4" in head_c, f"CPU header (WSL): {head_c.strip()}")
commit_line("examples_cpu4_s0.log")
headers("examples_cpu4_s0.log", windows=False)
diff = {k: (r["iou"], eg.get(k, {}).get("iou"), r["evals"], eg.get(k, {}).get("evals"), r["parts"], eg.get(k, {}).get("parts"))
        for k, r in ec.items() if k not in eg or abs(r["iou"] - eg[k]["iou"]) > 0.001 + EPS
        or r["evals"] != eg[k]["evals"] or r["parts"] != eg[k]["parts"]}
check(not diff, f"same IoU (+-.001), evals and parts: {diff}")
check(not any(r["clock"] for r in ec.values()), f"no CLOCK: {[k for k, r in ec.items() if r['clock']]}")
same = [k[0] for k in ec if same_prog(OUT / "examples_cpu4" / f"{k[0]}_s0.yaml", OUT / "examples_gate" / f"{k[0]}_s0.yaml")]
print(f"        byte-identical CPU-4 vs gate programs (report): {len(same)}/{len(ec)}")

# ---------------------------------------------------------------- CPU-4 rerun of the 6 slowest, real caps
cs = rows(OUT / "cpu4_slow6/results.jsonl")
cres = json.loads(read(OUT / "cpu4_slow6/results.json") or "{}").get("machine", {})
print(f"== CPU-4 rerun of the 6 slowest, real caps ({len(cs)}/6) ==")
check(len(cs) == 6, f"6 builds ({len(cs)})")
check("microsoft" in str(cres.get("env")).lower() and "cuda False" in str(cres.get("env")) and "threads 4" in str(cres.get("env")),
      f"CPU header (WSL): {cres.get('env')}")
headers("cpu4_slow6.log", windows=False)
for n, r in cs.items():
    g = gate.get(n, {})
    check(r["reach"] == g.get("reach") and r["identified"] == g.get("identified")
          and abs(r["iou"] - g.get("iou", -1)) <= 0.005 + EPS and not r["clock"] and r.get("commit") == tag_sha,
          f"{n}: CPU-4 {r['iou']:.4f} {r['seconds']:.0f}s clock {r['clock']} vs gate {g.get('iou')}"
          f" (byte-identical {same_prog(OUT / 'cpu4_slow6/progs' / f'{n}.yaml', OUT / 'gate_s0/progs' / f'{n}.yaml')})")

print("\ninputs (sha256[:16]):")
for k, v in sorted(inputs.items()):
    print(f"  {v}  {k}")
print(f"\nPRE-GATE {'READY for the advisor (then H1)' if not problems else 'NOT READY'}: {len(problems)} problem(s)")
sys.exit(1 if problems else 0)
