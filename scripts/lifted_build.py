"""D43 reference / cap-measurement builder (advisor 13 Dec, amendment 2; D40(1) method): blind builds with the three clocks lifted, timing
every stage-E call (discrete.enumerate_fields) and every final-phase call (_Search.final), programs saved.

  python scripts/lifted_build.py --out out/d43/cpu_lifted [--set m1v2|examples] [--seeds 0] [--threads 16] [NAME ...]
  PYTHONHASHSEED=1 python scripts/lifted_build.py --hashseed-probe --out out/... NAME ...   (D44(11)(v), never a reference)

Rows append to OUT/rows.jsonl (resumable: (name, seed) already there is skipped); programs to OUT/progs/NAME_sSEED.yaml.
Device: whatever torch sees (hide HIP/CUDA in the env for the CPU gate device)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

from polyzero import ir
from polyzero.bench.build_examples import blind_build
from polyzero.bench.m1_gate import lift_clocks, _git
from polyzero.bench.refine_examples import ROOT, environment
from polyzero.config import load_config
from polyzero.search import discrete as E
from polyzero.search import refine as R
import importlib  # noqa: E402
_b = importlib.import_module("polyzero.kernel.build")

_b.reference_only()  # D52 9(i): never a native arm
ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="*")
ap.add_argument("--out", required=True)
ap.add_argument("--set", choices=["m1v2", "examples"], default="m1v2")
ap.add_argument("--seeds", type=int, nargs="+", default=[0])
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--hashseed-probe", action="store_true",
                help="D44(11)(v): seed-independence rerun under a PYTHONHASHSEED other than 0; writes under out/ only")
a = ap.parse_args()
hashseed = os.environ.get("PYTHONHASHSEED")  # D44(11): read by the interpreter at start; environment() records it in env
def _seed(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


if a.hashseed_probe:
    if _seed(hashseed) in (None, 0):  # "00" is seed 0 to Python
        raise SystemExit("refusing: --hashseed-probe needs PYTHONHASHSEED set to a number other than 0 (D44(11)(v))")
    if not (ROOT / a.out).resolve().is_relative_to((ROOT / "out").resolve()):
        raise SystemExit("refusing: --hashseed-probe writes under out/ only (its rows are never a reference)")
elif hashseed != "0":  # D44(11): reference builds are pinned (set before the interpreter starts)
    raise SystemExit("refusing: run with PYTHONHASHSEED=0 (D44(11))")
torch.set_num_threads(a.threads)
assert torch.get_num_threads() == a.threads, (torch.get_num_threads(), a.threads)
out = ROOT / a.out
(out / "progs").mkdir(parents=True, exist_ok=True)
head = f"{environment()}  commit {_git('rev-parse', 'HEAD')[:10]}"
print(head, flush=True)
enum_calls, final_calls = [], []
orig_enum, orig_final = E.enumerate_fields, R._Search.final


def timed_enum(search, x, s):
    t = time.perf_counter()
    res = orig_enum(search, x, s)
    enum_calls.append({"budget": search.budget, "seconds": round(time.perf_counter() - t, 2), "evals": res[2]["evals"]})
    return res


def timed_final(self):
    t, e = time.perf_counter(), self.evals
    res = orig_final(self)
    final_calls.append({"budget": self.budget, "seconds": round(time.perf_counter() - t, 2), "evals": self.evals - e,
                        "checks": self.final_checks})
    return res


E.enumerate_fields, R._Search.final = timed_enum, timed_final
cfg = lift_clocks(load_config())
folder = ROOT / ("targets/m1v2" if a.set == "m1v2" else "examples")
names = a.names or sorted(p.stem for p in folder.glob("*.yaml") if p.stem not in ("difficulty", "families"))
done = set()
rows_path = out / "rows.jsonl"
if rows_path.exists():
    done = {(json.loads(l)["name"], json.loads(l)["seed"]) for l in rows_path.read_text().splitlines() if l.strip()}
for seed in a.seeds:
    for name in names:
        if (name, seed) in done:
            continue
        enum_calls.clear(), final_calls.clear()
        truth = ir.load(folder / f"{name}.yaml")
        t = time.perf_counter()
        prog, rep, s = blind_build(truth, cfg, seed)
        ir.save(prog, out / "progs" / f"{name}_s{seed}.yaml")
        row = {"name": name, "seed": seed, "set": a.set, "budget": truth.budget, "iou": round(s["iou_orbit"], 4),
               "parts": len(prog.parts), "evals": rep["evals"], "failures": [f.code for f in s["failures"]],
               "wall": round(time.perf_counter() - t, 1), "enum_calls": enum_calls[:], "final_calls": final_calls[:],
               "snap_ties": sum(x.get("snap_ties", 0) for x in rep["stages"]),  # D44(11)
               "stages": [{k: x.get(k) for k in ("stage", "evals", "seconds")} for x in rep["stages"]],
               "threads": torch.get_num_threads(), "cuda": torch.cuda.is_available(), "env": head}
        if a.hashseed_probe:
            row["hashseed_probe"] = hashseed
        print(json.dumps({k: row[k] for k in ("name", "seed", "iou", "parts", "evals", "wall")})
              + f" enum {[c['seconds'] for c in enum_calls]} final {[c['seconds'] for c in final_calls]}", flush=True)
        with rows_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
