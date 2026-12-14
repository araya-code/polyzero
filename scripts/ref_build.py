"""D43 amendment 2 (R): assemble the CPU-16 clocks-lifted reference and re-evaluate the D42(6) bar on it.

  python scripts/ref_build.py --m1v2 out/d43/cpu_lifted --examples out/d43/cpu_lifted_ex --commit <sha> --builder PATH
                               --idle "NOTE" [--note TEXT] [--cross docs/m1_8/d43_ref_partial] [--dest docs/m1_8/ref_cpu16]

Requires 66 clean rows (the 45 s0 + the 7 s0-2) built at 16 threads with no GPU on `--commit`. Writes DEST/rows.jsonl
(the builder rows + tier, reach, identified (45-prop gallery, D39(2)), part_ratio, floor), DEST/progs/NAME_sSEED.yaml
(LF), DEST/meta.json (commit, polyzero/ tree hash, sha256 of the builder script that actually ran (--builder), the idle
note (amendment 2: timing evidence only if idle), env, clean polyzero/targets/examples), DEST/bar.txt (the D42(6) bar on
the reference + the D40(1) cap evidence: per budget tier max stage-E / final() seconds and the proposal
max(current, ceil5(2 x max)), max refine/final seconds per eval vs s_per_eval_cpu4 x clock_factor) and DEST/SHA256SUMS
(every file above). Exit 1 if the reference is incomplete/unclean, built in more than one environment, the bar fails,
or (D44 3(b1)) an overlapping row of --cross (an earlier reference on another OS, folders m1v2/ and examples/ with
rows.jsonl + progs/) differs in program bytes (line endings normalised), evals, parts or IoU; the comparison goes into
meta.json as cross_os. Caps are proposals: advisor first.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml  # noqa: E402

from polyzero import ir  # noqa: E402
from polyzero.bench.m1_targets import gallery, identify  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.kernel import build  # noqa: E402
from polyzero.render import triangle_soup  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from pregate_common import xo_problems  # noqa: E402


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def load_rows(folder):
    rows = {}
    for line in (ROOT / folder / "rows.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[(r["name"], r["seed"])] = r
    return rows


def cross_os(cross, rows, a, T, identify_fn=None, floors=None):
    """D44(8) 3(b1): compare every row of an earlier reference (another OS) with this one. Identical = same program bytes
    (line endings normalised), evals, parts and IoU. Every mismatch records dIoU, reach (IoU >= T, no failures) on both,
    identified on both programs (m1v2, via identify_fn(name, program_path)), below_floor on both (examples) and the
    first stage whose evals differ. ok = pregate_common.xo_problems() is empty."""
    floors = floors or {}
    n_cross = n_cmp = 0
    ds, mism = [], []
    for sub, mine in (("m1v2", a.m1v2), ("examples", a.examples)):
        if not (cross / sub / "rows.jsonl").exists():
            continue
        for line in (cross / sub / "rows.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            n_cross += 1
            k = (o["name"], o["seed"])
            r = rows.get(k)
            if r is None:
                continue
            n_cmp += 1
            fw, fl = cross / sub / "progs" / f"{k[0]}_s{k[1]}.yaml", ROOT / mine / "progs" / f"{k[0]}_s{k[1]}.yaml"
            pa, pb = fw.read_bytes().replace(b"\r\n", b"\n"), fl.read_bytes().replace(b"\r\n", b"\n")
            d = round(r["iou"] - o["iou"], 4)
            ds.append(d)
            if pa == pb and (o["evals"], o["parts"], o["iou"]) == (r["evals"], r["parts"], r["iou"]):
                continue
            first = next((x.get("stage") for x, y in zip(o.get("stages", []), r.get("stages", []))
                          if x.get("evals") != y.get("evals")), None)
            m = {"set": sub, "name": k[0], "seed": k[1], "same_prog": pa == pb, "evals": [o["evals"], r["evals"]],
                 "parts": [o["parts"], r["parts"]], "iou": [o["iou"], r["iou"]], "d": d, "first_stage": first,
                 "reach_w": o["iou"] >= T and not o.get("failures"), "reach_l": r["iou"] >= T and not r.get("failures")}
            if sub == "m1v2" and identify_fn:
                m["id_w"], m["id_l"] = bool(identify_fn(k[0], fw)), bool(identify_fn(k[0], fl))
            if sub == "examples":
                m["below_floor_w"], m["below_floor_l"] = o["iou"] < floors.get(k[0], 0), r["iou"] < floors.get(k[0], 0)
            mism.append(m)
    xo = {"against": str(cross.relative_to(ROOT)) if cross.is_relative_to(ROOT) else str(cross), "rule": "D44(8)",
          "n_cross": n_cross, "n_cmp": n_cmp, "n_identical": n_cmp - len(mism),
          "mean_d": round(sum(ds) / len(ds), 5) if ds else None, "max_abs_d": max((abs(x) for x in ds), default=None),
          "mismatches": mism}
    xo["ok"] = not xo_problems(xo)
    return xo


def main():
    import importlib
    _b = importlib.import_module("polyzero.kernel.build")
    _b.reference_only()  # D52 9(i): never a native arm
    ap = argparse.ArgumentParser()
    ap.add_argument("--m1v2", required=True)
    ap.add_argument("--examples", required=True)
    ap.add_argument("--commit", required=True, help="the commit the reference was built on (its header)")
    ap.add_argument("--builder", required=True, help="the build script that produced the rows (hashed into meta.json)")
    ap.add_argument("--idle", required=True, help="Arjun's idle note for the run (amendment 2), e.g. 'yes: 13 Dec night' or 'no'")
    ap.add_argument("--dest", default="docs/m1_8/ref_cpu16")
    ap.add_argument("--note", default="D44 (R): native Linux CPU-16, GPU hidden, clocks lifted")
    ap.add_argument("--cross", help="D44 3(b1): an earlier reference (m1v2/, examples/) to compare overlapping rows with")
    a = ap.parse_args()
    cfg = load_config()
    T = cfg["m1"]["threshold"]
    problems = []
    m = load_rows(a.m1v2)
    e = load_rows(a.examples)
    folder = ROOT / "targets" / "m1v2"
    tiers = yaml.safe_load((folder / "difficulty.yaml").read_text(encoding="utf-8"))
    ex_names = sorted(p.stem for p in (ROOT / "examples").glob("*.yaml"))
    want = {(n, 0) for n in tiers} | {(n, s) for n in ex_names for s in (0, 1, 2)}
    have = set(m) | set(e)
    if have != want:
        problems.append(f"rows: missing {sorted(want - have)[:8]}, extra {sorted(have - want)[:8]}")
    commit = git("rev-parse", a.commit)
    dirty = git("status", "--porcelain", "--", "polyzero", "targets", "examples")
    if dirty:
        problems.append(f"polyzero/targets/examples not clean: {dirty.splitlines()[:5]}")
    for (n, s), r in {**m, **e}.items():
        if (r.get("threads") != 16 or r.get("cuda") is not False or "threads 16 cuda False" not in r.get("env", "")
                or f"commit {commit[:10]}" not in r.get("env", "") or "hashseed 0" not in r.get("env", "")):
            problems.append(f"{n} s{s}: not CPU-16 / hashseed 0 on {commit[:10]} ({r.get('threads')}, cuda {r.get('cuda')}, "
                            f"{r.get('env')})")  # D44(11): the reference is built with PYTHONHASHSEED=0
    envs = sorted({r.get("env") for r in {**m, **e}.values()})
    if len(envs) != 1:
        problems.append(f"rows built in {len(envs)} environments (D44: one): {envs}")
    dest = ROOT / a.dest
    (dest / "progs").mkdir(parents=True, exist_ok=True)
    gal = gallery(cfg, folder)
    floors = cfg["build"]["floors"]
    out_rows = []
    for (n, s), r in sorted({**m, **e}.items()):
        src = ROOT / (a.m1v2 if (n, s) in m else a.examples) / "progs" / f"{n}_s{s}.yaml"
        data = src.read_bytes().replace(b"\r\n", b"\n")
        (dest / "progs" / f"{n}_s{s}.yaml").write_bytes(data)
        row = dict(r)
        row["reach"] = r["iou"] >= T and not r["failures"]
        if (n, s) in m:
            prog = ir.load(dest / "progs" / f"{n}_s{s}.yaml")
            ok, _, runner, margin = identify(triangle_soup(build(prog, cfg)), gal, n, cfg)
            truth = ir.load(folder / f"{n}.yaml")
            row.update(tier=tiers[n], identified=bool(ok), runner_up=runner, margin=round(margin, 4),
                       part_ratio=round(r["parts"] / len(truth.parts), 3))
        else:
            row.update(floor=floors.get(n), below_floor=r["iou"] < floors.get(n, 0))
        out_rows.append(row)
    (dest / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out_rows), encoding="utf-8")
    builder = Path(a.builder).read_bytes().replace(b"\r\n", b"\n")
    meta = {"commit": commit, "polyzero_tree": git("rev-parse", f"{commit}:polyzero"),
            "builder": Path(a.builder).name, "builder_sha256": hashlib.sha256(builder).hexdigest(), "idle": a.idle,
            "clean_polyzero_targets_examples": not dirty, "env": sorted({r.get("env") for r in out_rows}),
            "rows": len(out_rows), "note": a.note}
    if a.cross:
        def ident(name, path):
            return identify(triangle_soup(build(ir.load(path), cfg)), gal, name, cfg)[0]
        xo = meta["cross_os"] = cross_os(ROOT / a.cross, {**m, **e}, a, T, ident, floors)
        print(f"3(b1) cross-OS (D44(8)): {xo['n_identical']}/{xo['n_cmp']} identical (n_cross {xo['n_cross']}), "
              f"mean dIoU {xo['mean_d']}, max |d| {xo['max_abs_d']}")
        for x in xo["mismatches"]:
            print(f"  {x['set']} {x['name']} s{x['seed']}: iou {x['iou']} d {x['d']:+.4f} evals {x['evals']} parts {x['parts']} "
                  f"same_prog {x['same_prog']} first {x['first_stage']} reach {x['reach_w']}->{x['reach_l']} "
                  f"id {x.get('id_w')}->{x.get('id_l')} below_floor {x.get('below_floor_w')}->{x.get('below_floor_l')}")
        for pr in xo_problems(xo):
            problems.append(f"3(b1) cross-OS D44(8): {pr}")
    (dest / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")

    # the D42(6) bar on the reference (amendment 2)
    m17 = {r["name"]: r for r in json.loads((ROOT / "docs/m1_gate/gpu_s0.json").read_text(encoding="utf-8"))["props"]}
    p45 = [r for r in out_rows if "tier" in r]
    t12 = [r for r in p45 if r["tier"] <= 2]
    ex = [r for r in out_rows if "tier" not in r]
    lines = []

    def bar(ok, text):
        lines.append(("  ok    " if ok else "  FAIL  ") + text)
        if not ok:
            problems.append("bar: " + text)

    below = [(r["name"], r["seed"], r["iou"]) for r in ex if r["below_floor"]]
    bar(len(ex) == 21 and not below, f"the 7 keep their floors on s0-2: {len(ex) - len(below)}/{len(ex)} (need 21/21) {below}")
    reach = sum(r["reach"] for r in t12)
    bar(reach >= 30, f"t1+2 reach {reach}/{len(t12)} (>= 30, pre-prune)")
    ident = sum(r["identified"] for r in t12)
    bar(ident == len(t12) == 32, f"t1+2 identified {ident}/{len(t12)} (32/32)")
    drops = {r["name"]: round(r["iou"] - m17[r["name"]]["iou"], 4) for r in p45 if r["iou"] - m17[r["name"]]["iou"] < -0.03 - 1e-9}
    bar(not drops, f"no prop drops > .03 vs M1.7: {drops}")
    mean = sum(r["iou"] for r in p45) / max(len(p45), 1)
    bar(mean >= 0.891, f"mean IoU {mean:.4f} (>= .891)")
    ratio = sum(r["part_ratio"] for r in p45) / max(len(p45), 1)
    lines.append(f"        mean part ratio {ratio:.3f} (report; CPU-4 dev 1.548, pre-prune 1.658)")
    lines.append(f"        failures: {[(r['name'], r['seed'], r['failures']) for r in out_rows if r['failures']]}")

    # D40(1) cap evidence (a proposal; the advisor rules before any config change)
    rf = cfg["refine"]
    lines.append(f"\nD40(1) cap evidence (idle: {a.idle}; timing evidence only if idle)")
    for key, calls, cur in (("refine.enum.max_seconds", "enum_calls", rf["enum"]["max_seconds"]),
                            ("refine.final_max_seconds", "final_calls", rf["final_max_seconds"])):
        for tier in cur:
            sec = [(c["seconds"], r["name"], r["seed"]) for r in out_rows for c in r[calls] if c["budget"] == tier]
            if not sec:
                lines.append(f"        {key}.{tier}: no calls (current {cur[tier]})")
                continue
            top = max(sec)
            prop = max(cur[tier], 5 * -(-2 * top[0] // 5))
            lines.append(f"        {key}.{tier}: max {top[0]} s ({top[1]} s{top[2]}), current {cur[tier]}, "
                         f"proposed {prop:g}{'  RAISE' if prop > cur[tier] else ''}")
    limit = cfg["build"]["s_per_eval_cpu4"] * cfg["build"]["clock_factor"]
    spe = []
    for r in out_rows:
        prev = 0.0
        for st in r["stages"]:
            if st["stage"] in ("refine", "final") and st["evals"]:
                spe.append((round((st["seconds"] - prev) / st["evals"], 3), r["name"], r["seed"], st["stage"]))
            prev = st["seconds"]
    worst = sorted(spe, reverse=True)[:5]
    lines.append(f"        refine/final stage s/eval max {worst} vs s_per_eval_cpu4 x clock_factor = {limit:g}"
                 f"{'  OVER' if worst and worst[0][0] > limit else ''} (final includes stage E and final(); report)")
    text = "D42(6) bar on the CPU-16 reference (D43 amendment 2)\n" + "\n".join(lines) + "\n" + \
        ("\nreference problems:\n" + "\n".join("  " + p for p in problems) + "\n" if problems else "\nREFERENCE OK\n")
    (dest / "bar.txt").write_text(text, encoding="utf-8")
    files = sorted(p for p in dest.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (dest / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(dest).as_posix()}\n"
                                             for p in files), encoding="utf-8")
    print(text)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
