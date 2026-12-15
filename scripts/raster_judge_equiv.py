"""D52 9(i) exception, pre-run evidence (advisor ruling Q1, 15 Dec): the native raster backend gives the torch raster's
raw buffers byte for byte at the Judge's own settings: hidden (hidden.res, views_for incl. the low orbit) and soft
(camera rig at judge.res). Seen sets only: the 45, the 7, every registered generator kind (seeds 0..N-1 per cell).
Exit 1 on any difference. Run it as `scripts/raster_judge_equiv.py` (the backend refuses any other caller)."""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def _init():
    torch.set_num_threads(1)


def one(job):
    from polyzero import ir
    from polyzero.config import load_config
    from polyzero.gen import generate
    from polyzero.gen.grammar import config
    from polyzero.judge.hidden import views_for
    from polyzero.kernel import build
    from polyzero.render import camera_rig, frame, raster, triangle_soup
    name, src = job
    cfg = load_config()
    prog = ir.load(src[1]) if src[0] == "file" else generate(*src[1:], config())
    soup = triangle_soup(build(prog, cfg))
    cpu = torch.device("cpu")
    out = {"name": name, "equal": True}
    for tag, views, res in (("hidden", views_for(soup, cfg), cfg["hidden"]["res"]),
                            ("soft", camera_rig(cfg, *frame(soup["verts"].reshape(-1, 3))), cfg["judge"]["res"])):
        raster.set_backend("torch")
        a = raster.rasterise(soup, views, res, cfg, cpu)
        raster.set_backend("native")
        b = raster.rasterise(soup, views, res, cfg, cpu)
        raster.set_backend("torch")
        out[tag] = bool(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))
        out["equal"] &= out[tag]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("PYTHONHASHSEED=0 required")
    from polyzero import native
    from polyzero.gen import PRESETS, registry
    if native.lib() is None:
        sys.exit(f"native library refused: {native.why_not()}")
    jobs = [(f"m1v2/{p.stem}", ("file", str(p))) for p in sorted((ROOT / "targets/m1v2").glob("[0-9]*.yaml"))]
    jobs += [(f"examples/{p.stem}", ("file", str(p))) for p in sorted((ROOT / "examples").glob("[0-9a-z]*.yaml"))]
    for k, m in sorted(registry().items()):
        jobs += [(f"{k}/{b}/{p}/{s}", ("gen", k, b, p, s)) for b in m.BUDGETS for p in PRESETS for s in range(a.seeds)]
    t0 = time.time()
    # render.raster allows the native backend only in build_dataset_v0.py and this script (its pre-run evidence)
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool:
        rows = pool.map(one, jobs, chunksize=2)
    bad = [r for r in rows if not r["equal"]]
    s = {"n": len(rows), "different": len(bad), "first_different": bad[:10], "wall_s": round(time.time() - t0),
         "native": native.provenance()}
    Path(a.out).write_text(json.dumps(s, indent=1, sort_keys=True))
    print(json.dumps({k: s[k] for k in ("n", "different", "wall_s")}))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
