"""STOP D (step-7 advisor review change 14, pre-registered; M2 plan step 7): one look at the test split.

  python scripts/stop_d.py --ckpt RUN/best.pt --programs OUT/programs.jsonl --manifest OUT/manifest.json
        --canaries OUT/canaries.jsonl --canaries-sha SHA --out out/step7/stop_d/<run name>

Setup: the selected checkpoint; greedy decode (policy + residuals + masks; no refine, no value); fp32 on CPU, 4
threads, GPU hidden (refused otherwise); a clean tree (R11). Measurement: every test-split program once (regenerated +
NF-hash checked as the dataset was built); IoU = judge v1 mean orbit IoU (`iou_orbit`, judge res 128, the target's
rig) by the numpy reference kernel; any failure = 0 and counted (no decode, an IR / kernel error, a Fast gate).
Reported: mean test IoU (the bar: >= 0.85; the advisor gives PASS/FAIL from these rows), per family, kind and budget;
held-out kinds (split held_out: generator kinds never trained, report only); the 7; the 45 (targets/m1v2); the compute
re-check (decode seconds per program by budget). Canaries before and after (R5). One look: the output directory must
not exist, and every run is appended to out/step7/stop_d/LOOKS.jsonl (a fix round = a new run; both are reported).
Never targets/h1, targets/h2.
"""
import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.model.brain_v1 import load_weights, make  # noqa: E402
from polyzero.model.provenance import provenance, require_clean  # noqa: E402

BAR = 0.85
LOOKS = ROOT / "out/step7/stop_d/LOOKS.jsonl"


def programs(path, split, cfg, limit=0):
    from polyzero.gen import generate
    from polyzero.kernel import width_nf
    out, bad = [], 0
    for line in open(path):
        r = json.loads(line)
        if r["split"] != split:
            continue
        nf, _, _ = width_nf.normalise(generate(r["kind"], r["budget"], r["preset"], r["seed"], cfg), cfg, check=False)
        if ir.canonical_hash(nf, cfg) != r["hash"]:
            bad += 1
            continue
        out.append((f"{r['kind']}/{r['budget']}/{r['preset']}/{r['seed']}", nf, r))
        if limit and len(out) >= limit:
            break
    return out, bad


def files(folder, pattern):
    paths = sorted((ROOT / folder).glob(pattern))
    if any("targets/h1" in str(p) or "targets/h2" in str(p) for p in paths):
        raise SystemExit("refusing H1/H2 (R7)")
    return [(f"{folder}/{p.stem}", ir.load(p), None) for p in paths]


def summary(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append(r["iou"])
    return {k: {"n": len(v), "mean_iou": round(sum(v) / len(v), 4), "zero": sum(x == 0.0 for x in v)}
            for k, v in sorted(g.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--programs", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--canaries", required=True)
    ap.add_argument("--canaries-sha", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="dirty tree allowed, no LOOKS entry, train rows stand in for "
                    "test (--smoke-limit), good-only canaries allowed: never a result")
    ap.add_argument("--smoke-limit", type=int, default=4)
    a = ap.parse_args()
    if torch.cuda.is_available():
        raise SystemExit("refusing: hide the GPU (STOP D is fp32 on CPU)")
    if not a.smoke:
        require_clean()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: one look per run directory")
    out.mkdir(parents=True)
    torch.set_num_threads(a.threads)
    from canary_check import check
    from build_dataset_v0 import kinds_v1
    from eval_step7 import decode_score
    cfg = load_config()
    train_k, held_k = kinds_v1()
    family = {k: f for k, (f, _) in {**train_k, **held_k}.items()}
    prov = provenance(ckpt=a.ckpt, programs=a.programs, manifest=a.manifest, canaries=a.canaries)
    if not a.smoke:
        with LOOKS.open("a") as f:
            f.write(json.dumps({"out": str(out), "ckpt": a.ckpt, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                "git": prov["git"]}) + "\n")
    c0 = check(a.canaries, a.canaries_sha, workers=a.threads, require_both=not a.smoke)
    (out / "canary_before.json").write_text(json.dumps(c0))
    if not c0["ok"]:
        raise SystemExit("canary miss before STOP D (R5)")
    z = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = make(z["preset"], cfg)
    load_weights(model, z["model"])
    model.eval()
    test, bad_test = programs(a.programs, "train" if a.smoke else "test", cfg, a.smoke_limit if a.smoke else 0)
    held, bad_held = programs(a.programs, "held_out", cfg, a.smoke_limit if a.smoke else 0)
    sets = [("test", test), ("held_out", held), ("seven", files("examples", "[0-9a-z]*.yaml")),
            ("m1v2", files("targets/m1v2", "[0-9]*.yaml"))]
    if a.smoke:
        sets = [(n, p[:a.smoke_limit]) for n, p in sets]
    rows = []
    with (out / "rows.jsonl").open("w") as f:
        for set_name, progs in sets:
            for name, prog, src in progs:
                row = dict(decode_score(model, name, prog, cfg), set=set_name, ckpt_step=z.get("step"))
                if src:
                    row.update(kind=src["kind"], budget=src["budget"], preset=src["preset"],
                               family=family.get(src["kind"]))
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()
    c1 = check(a.canaries, a.canaries_sha, workers=a.threads, require_both=not a.smoke)
    (out / "canary_after.json").write_text(json.dumps(c1))
    by_set = {s: [r for r in rows if r["set"] == s] for s, _ in sets}
    t = by_set["test"]
    mean = sum(r["iou"] for r in t) / len(t) if t else 0.0
    zero = defaultdict(int)
    for r in t:
        if r["iou"] == 0.0:
            zero[r["error"] or ",".join(sorted(set(r["gate"]))) or "zero_iou"] += 1
    secs = defaultdict(list)
    for r in t:
        secs[r["budget"]].append(r["seconds"])
    res = {"bar": BAR, "test_n": len(t), "test_mean_iou": round(mean, 5), "bar_met": bool(t) and mean >= BAR,
           "test_hash_mismatch": bad_test, "held_hash_mismatch": bad_held, "test_zero_reasons": dict(zero),
           "test_by_family": summary(t, lambda r: r["family"]), "test_by_kind": summary(t, lambda r: r["kind"]),
           "test_by_budget": summary(t, lambda r: r["budget"]),
           "held_out_by_kind": summary(by_set["held_out"], lambda r: r["kind"]),
           "seven": summary(by_set["seven"], lambda r: r["name"]), "m1v2": summary(by_set["m1v2"], lambda r: "all"),
           "compute": {b: {"n": len(v), "mean_s": round(statistics.mean(v), 3),
                           "p95_s": round(sorted(v)[int(0.95 * (len(v) - 1))], 3)} for b, v in sorted(secs.items())},
           "canaries_ok": [c0["ok"], c1["ok"]], "smoke": a.smoke, "provenance": prov, "ckpt_step": z.get("step"),
           "threads": a.threads}
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("test_n", "test_mean_iou", "bar_met", "test_zero_reasons", "canaries_ok")}))
    if not c1["ok"]:
        raise SystemExit("canary miss after STOP D (R5): the run is void")


if __name__ == "__main__":
    main()
