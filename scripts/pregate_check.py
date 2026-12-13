"""D42(7) + D43 (amendments 1-2) + D44 pre-gate check (read-only): reads the outputs of scripts/pregate.py and prints
every condition.  python scripts/pregate_check.py [OUT] [--tag m1.8-gate] [--ref docs/m1_8/ref_cpu16]   (exit 1 = NOT READY)

Gate configuration (D44) = native Linux CPU, GPU hidden, 16 threads, the reference's torch build. Reference (R) = the
CPU-16 clocks-lifted programs in --ref, built on the gate host, verified by its SHA256SUMS, built on the tag's polyzero/
tree (or a tree that differs only in the stage-E / final cap keys of polyzero/configs/default.yaml, which do not affect a
clocks-lifted build; reported).
Conditions: D42(3) guard on the 45 gate s0 vs M1.7 docs/m1_gate/gpu_s0.json (no prop drops > .03, mean >= .891,
t1+2 reach >= 26); no CLOCK; every gate + export; t1+2 wall <= 450 s; D42(5) no kept start with start-refine
passed=False; the 7 s0-2 all PASS, no BELOW-FLOOR, no CLOCK; 3(a) gate rows = reference on every clock-free row
(byte-identical program, same evals, parts, IoU); 3(c) rebuild3 = gate rows = reference; 3(b1) cross-OS portability
(D44(8)): pregate_common.xo_problems() on the reference meta.cross_os (vs the Windows CPU-16 partial) is empty;
3(b2) CPU-4 s0 on the 7: no CLOCK, same PASS, IoU +-.005; rule 7 slow-6 CPU-4: no CLOCK, same reach/ID, IoU +-.005;
a clock-free CPU-4 mismatch goes to (T): the reference program (gate-host CPU-16, clocks lifted) must be
byte-identical to the gate program with the same evals (thread-count variance, recorded) else FAIL. Provenance: every
row on the tag, clean tree, headers on the tag / clean / idle=yes / native Linux (no WSL) / torch = reference, gate logs
device=cpu threads=16 cuda=False, CPU-4 logs threads=4. Reported: n_cmp, CLOCK rows with the reference's stage
times, tris > 500, ms/eval (> 2x tier median: load), part ratio, prune cost, input sha256.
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
from pregate_common import XO_IOU, XO_MEAN, rebuild3_names, same_prog, xo_problems  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default="out/m18_pregate")
ap.add_argument("--tag", default="m1.8-gate")
ap.add_argument("--ref", default="docs/m1_8/ref_cpu16")
a = ap.parse_args()
OUT, REF = ROOT / a.out, ROOT / a.ref
EPS = 1e-9
CAP_KEYS = ("refine.enum.max_seconds.", "refine.final_max_seconds.")
problems, notes, inputs = [], [], {}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def read(path):
    if not path.exists():
        return ""
    data = path.read_bytes()
    inputs[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = hashlib.sha256(data).hexdigest()[:16]
    return data.decode("utf-8", errors="replace")


def jsonl(path, key=lambda r: r["name"]):
    d = {}
    for line in read(path).splitlines():
        if line.strip():
            r = json.loads(line)
            d[key(r)] = r
    return d


def check(ok, text):
    print(("  ok    " if ok else "  FAIL  ") + text)
    if not ok:
        problems.append(text)


def linux_env(env):
    """D44: native Linux (not WSL), no GPU; the torch build of the reference when it is known."""
    env = str(env)
    return ("Linux" in env and "microsoft" not in env.lower() and "cuda False" in env
            and (not REF_TORCH or f"torch {REF_TORCH} " in env))


def headers(log, kind):
    """kind: gate (device=cpu threads=16), cpu4 (threads=4); both native Linux with the reference's torch (D44)."""
    need = {"gate": "device=cpu threads=16 cuda=False", "cpu4": "threads=4 cuda=False"}[kind]
    hs = [l for l in read(OUT / log).splitlines() if l.startswith("# pregate ")]
    bad = [h[:160] for h in hs if f"tag={a.tag} " not in h or "dirty=False" not in h or " idle=yes" not in h
           or "host=Linux" not in h or "microsoft" in h.lower() or need not in h
           or (REF_TORCH and f"torch={REF_TORCH} " not in h)]
    check(bool(hs) and not bad, f"{log}: {len(hs)} pregate header(s) on tag, clean, idle=yes, native Linux, torch "
                                f"{REF_TORCH}, {kind}; bad: {bad}")


def commit_line(log):
    c = next((l.split()[2:] for l in read(OUT / log).splitlines() if l.startswith("# commit ")), None)
    check(bool(c) and c[0] == tag_sha and "DIRTY" not in c, f"{log}: # commit {c} = tag {tag_sha[:10]}, not DIRTY")


tag_sha = git("rev-list", "-n", "1", a.tag)
m17 = {r["name"]: r for r in json.loads(read(ROOT / "docs/m1_gate/gpu_s0.json") or '{"props": []}')["props"]}

# ---------------------------------------------------------------- (R) the reference
print(f"== (R) reference {a.ref} ==")
sums = read(REF / "SHA256SUMS")
bad_sum = [f for h, f in (l.split("  ", 1) for l in sums.splitlines() if l.strip())
           if not (REF / f).exists() or hashlib.sha256((REF / f).read_bytes()).hexdigest() != h]
check(bool(sums) and not bad_sum, f"SHA256SUMS verified ({len(sums.splitlines())} files); bad: {bad_sum[:5]}")
ref_posix = Path(a.ref).as_posix()
committed = git("show", f"{a.tag}:{ref_posix}/SHA256SUMS") if tag_sha else ""
check(bool(sums) and committed.replace("\r\n", "\n").strip() == sums.replace("\r\n", "\n").strip(),
      f"reference SHA256SUMS = the one committed in tag {a.tag}")
listed = sorted(l.split("  ", 1)[1] for l in sums.splitlines() if l.strip())
progs = [f for f in listed if f.startswith("progs/") and f.endswith(".yaml")]
check(len(progs) == 66 and sorted(set(listed) - set(progs)) == ["bar.txt", "meta.json", "rows.jsonl"],
      f"SHA256SUMS lists exactly rows.jsonl, meta.json, bar.txt + 66 programs ({len(progs)} programs, others "
      f"{sorted(set(listed) - set(progs))})")
meta = json.loads(read(REF / "meta.json") or "{}")
_t = re.search(r"torch (\S+)", " ".join(meta.get("env") or []))
REF_TORCH = _t[1] if _t else None
check(len(meta.get("env") or []) == 1 and linux_env(meta["env"][0]) and "threads 16" in meta["env"][0],
      f"reference built in one environment, native Linux CPU-16 (D44): {meta.get('env')}")
ref = jsonl(REF / "rows.jsonl", key=lambda r: (r["name"], r["seed"]))
check(len(ref) == 66 and "REFERENCE OK" in read(REF / "bar.txt"), f"66 reference rows ({len(ref)}) and its D42(6) bar OK (bar.txt)")
print(f"        reference builder {meta.get('builder')} sha256 {str(meta.get('builder_sha256'))[:16]}, idle {meta.get('idle')!r}, "
      f"clean inputs {meta.get('clean_polyzero_targets_examples')}")
INPUT_DIRS = ("polyzero", "targets/m1v2", "examples")
changed = git("diff", "--name-only", meta.get("commit", "HEAD"), a.tag, "--", *INPUT_DIRS).split() \
    if tag_sha and meta.get("commit") else ["no tag or no reference commit"]
keys, lowered = [], []
if changed == ["polyzero/configs/default.yaml"]:
    import yaml

    def flat(d, pre=""):
        o = {}
        for k, v in (d or {}).items():
            o.update(flat(v, f"{pre}{k}.") if isinstance(v, dict) else {f"{pre}{k}": v})
        return o
    x = flat(yaml.safe_load(git("show", f"{meta['commit']}:polyzero/configs/default.yaml")))
    y = flat(yaml.safe_load(git("show", f"{a.tag}:polyzero/configs/default.yaml")))
    keys = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
    lowered = [k for k in keys if not isinstance(x.get(k), (int, float)) or not isinstance(y.get(k), (int, float)) or y[k] < x[k]]
ok = not changed or (changed == ["polyzero/configs/default.yaml"] and keys and all(k.startswith(CAP_KEYS) for k in keys)
                     and not lowered)
check(ok, f"reference commit vs tag on {INPUT_DIRS}: identical, or only cap keys raised; files {changed}, keys {keys}, "
          f"lowered/non-numeric {lowered}")

# ---------------------------------------------------------------- the 45, gate device s0
gate = jsonl(OUT / "gate_s0/results.jsonl")
print(f"== the 45, gate device s0 ({len(gate)}/45 rows) ==")
check(len(gate) == 45, f"all 45 built ({len(gate)})")
mach = json.loads(read(OUT / "gate_s0/results.json") or "{}").get("machine", {})
check(bool(tag_sha) and all(r.get("commit") == tag_sha for r in gate.values()),
      f"every row on tag {a.tag} ({tag_sha[:10]}): {sorted({(r.get('commit') or '')[:10] for r in gate.values()})}")
check(mach.get("dirty") is False and mach.get("gpu") is None, f"results.json: clean tree, no GPU (gpu {mach.get('gpu')}, dirty {mach.get('dirty')})")
env45 = str(mach.get("env"))
check(linux_env(env45) and "threads 16" in env45, f"gate45 env native Linux, cuda False, threads 16, torch {REF_TORCH}: {env45}")
headers("gate_s0.log", "gate")
t12 = [n for n in gate if gate[n]["tier"] <= 2]
reach = sum(gate[n]["reach"] and not gate[n]["failures"] for n in t12)
mean = sum(r["iou"] for r in gate.values()) / max(len(gate), 1)
drops = {n: round(gate[n]["iou"] - m17[n]["iou"], 4) for n in gate if gate[n]["iou"] - m17[n]["iou"] < -0.03 - EPS}
check(reach >= 26, f"t1+2 reach {reach}/{len(t12)} (>= 26)")
print(f"        t1+2 identified {sum(gate[n]['identified'] for n in t12)}/{len(t12)}")
check(mean >= 0.891, f"mean IoU {mean:.4f} (>= .891)")
check(not drops, f"no prop drops > .03 vs M1.7: {drops}")
check(not any(r["failures"] for r in gate.values()), f"every full gate: {[n for n, r in gate.items() if r['failures']]}")
check(all(r.get("export_ok") is True for r in gate.values()), f"every Blender export ok: {[n for n, r in gate.items() if r.get('export_ok') is not True]}")
clocked = {n: r["clock"] for n, r in gate.items() if r["clock"]}
check(not clocked, f"no CLOCK: {clocked}")
for n in clocked:
    rr = ref.get((n, 0), {})
    print(f"        CLOCK {n}: reference stage E {[c['seconds'] for c in rr.get('enum_calls', [])]} s, "
          f"final {[c['seconds'] for c in rr.get('final_calls', [])]} s, budget {rr.get('budget')}")
slow = {n: gate[n]["seconds"] for n in t12 if gate[n]["seconds"] > 450}
check(not slow, f"t1+2 max wall {max((gate[n]['seconds'] for n in t12), default=0):.0f} s; > 450 s: {slow}")
bad = [n for n, r in gate.items() if r.get("start_kept") and r.get("start_refine_passed") is False]
check(not bad, f"D42(5) no kept start ends its start refine with passed=False: {bad}")
mism, n_cmp = {}, 0
for n, r in gate.items():
    if r["clock"]:
        continue
    n_cmp += 1
    rr = ref.get((n, 0), {})
    if not (same_prog(OUT / "gate_s0/progs" / f"{n}.yaml", REF / "progs" / f"{n}_s0.yaml") and rr.get("evals") == r["evals"]
            and rr.get("parts") == r["parts"] and abs(rr.get("iou", -1) - r["iou"]) <= EPS):
        mism[n] = (r["iou"], rr.get("iou"), r["evals"], rr.get("evals"), r["parts"], rr.get("parts"))
check(not mism, f"3(a) gate = reference on {n_cmp} clock-free props (byte-identical program, evals, parts, IoU): {mism}")
tris = {n: r["tris"] for n, r in gate.items() if r.get("tris", 0) > 500}
print(f"        tris > 500 (outside the s_per_eval_cpu4 range, D40(1); report): {tris}")
by_tier = {}
for r in gate.values():
    by_tier.setdefault(r["tier"], []).append(1000 * r["seconds"] / max(r["evals"], 1))
med = {t: statistics.median(v) for t, v in by_tier.items()}
load = {n: round(1000 * r["seconds"] / max(r["evals"], 1)) for n, r in gate.items()
        if 1000 * r["seconds"] / max(r["evals"], 1) > 2 * med[r["tier"]]}
print(f"        ms/eval median by tier {({t: round(v) for t, v in med.items()})}; > 2x median (load?): {load}")
ratio = [r["part_ratio"] for r in gate.values() if "part_ratio" in r]
print(f"        mean part ratio {sum(ratio) / max(len(ratio), 1):.3f}; pruned parts {sum(r.get('final_pruned', 0) for r in gate.values())}; "
      f"prune evals max {max((r.get('final_prune_evals') or 0 for r in gate.values()), default=0)}, "
      f"prune seconds max {max((r.get('final_prune_seconds') or 0 for r in gate.values()), default=0)}")

# ---------------------------------------------------------------- 3(c) rebuild with clocks lifted
rb = jsonl(OUT / "rebuild3/results.jsonl")
want = rebuild3_names(gate) if len(gate) == 45 else []
print(f"== 3(c) rebuild3, clocks lifted ({len(rb)}/3) ==")
check(bool(want) and set(rb) == set(want), f"rebuilds {sorted(rb)} = expected {want}")
renv = str(json.loads(read(OUT / "rebuild3/results.json") or "{}").get("machine", {}).get("env"))
check(linux_env(renv) and "threads 16" in renv, f"rebuild3 env native Linux, cuda False, threads 16: {renv}")
headers("rebuild3.log", "gate")
for n, r in rb.items():
    check(r.get("clocks_lifted") is True and not r["clock"] and r.get("commit") == tag_sha and r["evals"] == gate.get(n, {}).get("evals")
          and same_prog(OUT / "rebuild3/progs" / f"{n}.yaml", OUT / "gate_s0/progs" / f"{n}.yaml")
          and same_prog(OUT / "rebuild3/progs" / f"{n}.yaml", REF / "progs" / f"{n}_s0.yaml"),
          f"{n}: clocks lifted, on tag, byte-identical to the gate row and the reference, evals {r['evals']}")

# ---------------------------------------------------------------- the 7 examples
LINE = re.compile(r"^(\w+)\s+s(\d) IoU ([\d.]+) (PASS|FAIL)(.*?) parts\s+(\d+).*?evals\s+(\d+)/")


def examples(path):
    d, head, seen = {}, "", []
    for line in read(path).splitlines():
        if line.startswith("# python"):
            head = line
        m = LINE.match(line)
        if m:
            seen.append((m[1], int(m[2])))
            d[(m[1], int(m[2]))] = {"iou": float(m[3]), "pass": m[4] == "PASS", "below": "BELOW-FLOOR" in line,
                                    "clock": "CLOCK" in line, "parts": int(m[6]), "evals": int(m[7]),
                                    "bad_start": "start kept" in line and "refine passed False" in line}
    reruns = sorted({k for k in seen if seen.count(k) > 1})
    print(f"        {path.name}: reruns (latest line counts): {reruns or 'none'}")
    return d, head


eg, head_g = examples(OUT / "examples_gate_s012.log")
print(f"== the 7 examples, gate device s0-2 ({len(eg)}/21) ==")
check(len(eg) == 21, f"21 builds ({len(eg)})")
check(linux_env(head_g) and "threads 16" in head_g, f"gate header: {head_g.strip()}")
commit_line("examples_gate_s012.log")
headers("examples_gate_s012.log", "gate")
check(all(r["pass"] for r in eg.values()), f"all PASS: {[k for k, r in eg.items() if not r['pass']]}")
check(not any(r["below"] for r in eg.values()), f"no BELOW-FLOOR: {[k for k, r in eg.items() if r['below']]}")
check(not any(r["clock"] for r in eg.values()), f"no CLOCK: {[k for k, r in eg.items() if r['clock']]}")
check(not any(r["bad_start"] for r in eg.values()), f"D42(5) no kept start with refine passed False: {[k for k, r in eg.items() if r['bad_start']]}")
mism = {k: (r["iou"], ref.get(k, {}).get("iou"), r["evals"], ref.get(k, {}).get("evals")) for k, r in eg.items() if not r["clock"] and not (
    same_prog(OUT / "examples_gate" / f"{k[0]}_s{k[1]}.yaml", REF / "progs" / f"{k[0]}_s{k[1]}.yaml")
    and ref.get(k, {}).get("evals") == r["evals"] and ref.get(k, {}).get("parts") == r["parts"]
    and abs(ref.get(k, {}).get("iou", -1) - r["iou"]) <= 0.0005 + EPS)}
check(not mism, f"3(a) gate = reference on the 7 s0-2 (byte-identical program, evals, parts): {mism}")

# ---------------------------------------------------------------- 3(b1) cross-OS portability (D44(8))
xo = meta.get("cross_os") or {}
print(f"== 3(b1) cross-OS portability vs {xo.get('against')} (D44(8): |d| <= {XO_IOU}, |mean| <= {XO_MEAN}) ==")
print(f"        {xo.get('n_identical')}/{xo.get('n_cmp')} identical (n_cross {xo.get('n_cross')}), mean dIoU {xo.get('mean_d')}, "
      f"max |d| {xo.get('max_abs_d')}")
for x in xo.get("mismatches", []):
    print(f"        {x.get('set')} {x.get('name')} s{x.get('seed')}: d {x.get('d')} same_prog {x.get('same_prog')} "
          f"first {x.get('first_stage')} reach {x.get('reach_w')}->{x.get('reach_l')} id {x.get('id_w')}->{x.get('id_l')} "
          f"below_floor {x.get('below_floor_w')}->{x.get('below_floor_l')}")
xp = xo_problems(xo)  # recomputed from the per-row fields, never meta's "ok"
check(not xp, f"3(b1) D44(8) rule holds: {xp}")


def t_diag(key, gate_prog, label, gate_evals=None):
    """(T), D44: a clock-free CPU-4 mismatch counts as thread-count variance only if the reference (the gate host's
    CPU-16 clocks-lifted build, verified above against the tag's tree) has the gate program byte for byte with the
    gate's evals."""
    r = ref.get(key, {})
    ok = same_prog(REF / "progs" / f"{key[0]}_s{key[1]}.yaml", gate_prog) and r.get("evals") == gate_evals
    check(ok, f"(T) {label}: reference CPU-16 lifted program = gate program, evals {r.get('evals')} vs {gate_evals}")
    if ok:
        notes.append(f"thread-count variance (recorded, not a stop): {label}")


# ---------------------------------------------------------------- 3(b2) CPU-4 on the 7
ec, head_c = examples(OUT / "examples_cpu4_s0.log")
print(f"== 3(b2) CPU-4 s0 on the 7, real caps ({len(ec)}/7) ==")
check(len(ec) == 7, f"7 builds ({len(ec)})")
check(linux_env(head_c) and "threads 4" in head_c, f"CPU-4 header (native Linux): {head_c.strip()}")
commit_line("examples_cpu4_s0.log")
headers("examples_cpu4_s0.log", "cpu4")
check(not any(r["clock"] for r in ec.values()), f"no CLOCK: {[k for k, r in ec.items() if r['clock']]}")
for k, r in sorted(ec.items()):
    g = eg.get(k, {})
    if r["clock"]:
        continue
    if r["pass"] == g.get("pass") and abs(r["iou"] - g.get("iou", -9)) <= 0.005 + EPS:
        print(f"  ok    {k[0]}: CPU-4 {r['iou']:.3f} vs gate {g.get('iou')} (byte-identical "
              f"{same_prog(OUT / 'examples_cpu4' / f'{k[0]}_s0.yaml', OUT / 'examples_gate' / f'{k[0]}_s0.yaml')})")
    else:
        t_diag(k, OUT / "examples_gate" / f"{k[0]}_s0.yaml", f"{k[0]} s0", g.get("evals"))

# ---------------------------------------------------------------- rule 7: CPU-4 slow-6, real caps
cs = jsonl(OUT / "cpu4_slow6/results.jsonl")
cres = json.loads(read(OUT / "cpu4_slow6/results.json") or "{}").get("machine", {})
reruns = sorted(n for n in cs if sum(json.loads(l)["name"] == n for l in read(OUT / "cpu4_slow6/results.jsonl").splitlines() if l.strip()) > 1)
print(f"        rule 7 reruns (latest row counts): {reruns or 'none'}")
slow6 = sorted(gate, key=lambda n: -gate[n]["seconds"])[:6] if len(gate) == 45 else []
print(f"== rule 7: CPU-4 rerun of the 6 slowest, real caps ({len(cs)}/6) ==")
check(len(cs) == 6 and set(cs) == set(slow6), f"the 6 slowest gate props {slow6} = {sorted(cs)}")
check(linux_env(cres.get("env")) and "threads 4" in str(cres.get("env")), f"CPU-4 env (native Linux): {cres.get('env')}")
headers("cpu4_slow6.log", "cpu4")
for n, r in sorted(cs.items()):
    g = gate.get(n, {})
    check(not r["clock"] and r.get("commit") == tag_sha, f"{n}: CPU-4 no CLOCK, on tag ({r['seconds']:.0f} s, clock {r['clock']})")
    if r["clock"]:
        continue
    if r["reach"] == g.get("reach") and r["identified"] == g.get("identified") and abs(r["iou"] - g.get("iou", -9)) <= 0.005 + EPS:
        print(f"  ok    {n}: CPU-4 {r['iou']:.4f} vs gate {g.get('iou')} (byte-identical "
              f"{same_prog(OUT / 'cpu4_slow6/progs' / f'{n}.yaml', OUT / 'gate_s0/progs' / f'{n}.yaml')})")
    else:
        t_diag((n, 0), OUT / "gate_s0/progs" / f"{n}.yaml", n, g.get("evals"))

print("\nnotes:" + ("".join(f"\n  {x}" for x in notes) or " none"))
print("\ninputs (sha256[:16]):")
for k, v in sorted(inputs.items()):
    print(f"  {v}  {k}")
print(f"\nPRE-GATE {'READY for the advisor (then H1)' if not problems else 'NOT READY'}: {len(problems)} problem(s)")
sys.exit(1 if problems else 0)
