"""D44(10) A/B check: run polyzero.bench.m1_gate with every rasterise call done by BOTH the frozen window-wide version
(tests/raster_old.py) and the current one; stop at the first call whose depth or ids differ (torch.equal); print the
call count and both rasterise times at exit.
  python scripts/raster_ab.py --set m1v2 --names 43_burger --out out/raster_check --threads 16 --allow-dirty
(results/programs come from the OLD version, so the build is the reference build; its wall time is inflated)."""
import atexit
import importlib
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import polyzero.render.raster as R  # noqa: E402
from raster_old import rasterise as OLD  # noqa: E402

NEW = R.rasterise
st = {"n": 0, "old": 0.0, "new": 0.0}


def both(*a, **k):
    t0 = time.perf_counter()
    o = OLD(*a, **k)
    t1 = time.perf_counter()
    n = NEW(*a, **k)
    t2 = time.perf_counter()
    st["old"] += t1 - t0
    st["new"] += t2 - t1
    st["n"] += 1
    if not (torch.equal(o[0], n[0]) and torch.equal(o[1], n[1])):
        print(f"MISMATCH at call {st['n']}", flush=True)
        sys.exit(3)
    return o


for m in ("polyzero.render", "polyzero.render.raster", "polyzero.judge.hidden", "polyzero.judge.soft",
          "polyzero.judge.blind", "polyzero.search.add", "polyzero.search.carve", "polyzero.bench.colour_iou",
          "polyzero.bench.m1_targets", "polyzero.bench.contact_sheet", "polyzero.bench.target_features"):
    mod = importlib.import_module(m)
    if getattr(mod, "rasterise", None) is NEW:
        mod.rasterise = both
atexit.register(lambda: print(f"RASTER CHECK calls {st['n']} identical; old {st['old']:.1f}s new {st['new']:.1f}s", flush=True))

if __name__ == "__main__":
    from polyzero.bench import m1_gate
    m1_gate.main(sys.argv[1:])
