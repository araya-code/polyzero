"""Step-7 Q4 / change 5 evidence: the committed-only canvas fold (state.commit in part order) vs one full raster, on
the seen sets (codec_bakeoff.sources: the 45, the 7, registered generator kinds; h1/h2 refused). Per program, every
committed prefix: (1) the fold of the decoded program's built parts = the fold of the prefix program's build (byte
identity: precompute == search); (2) pixels where the fold differs from the full raster (report; the leaf rule is the
fold, so a tie decided differently is a definition, not an error). Counts only."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from codec_bakeoff import _load, sources
    from polyzero.config import load_config
    from polyzero.gen import registry
    from polyzero.ir.schema import Program
    from polyzero.kernel import build
    from polyzero.model import actions as A
    from polyzero.model import fields as F
    from polyzero.model.normal_form import part_order
    from polyzero.model.state import committed, full_canvas, state_canvas
    from polyzero.render import frame
    cfg = load_config()
    c = F.codec_options(F.table())
    kinds = [k for k in a.kinds.split(",") if k] or sorted(registry())
    out = {"programs": 0, "prefixes": 0, "fold_vs_prefix_build_differ": 0, "fold_vs_full_pixels": 0,
           "fold_vs_full_prefixes": 0, "pixels_per_prefix": 0, "errors": 0, "examples": []}
    for name, src in sources(kinds, a.seeds):
        try:
            dec = A.decode(A.encode(_load(src, cfg), cfg, c=c), cfg, c=c)
            full = build(dec, cfg)
        except Exception as e:  # counted
            out["errors"] += 1
            continue
        centre, radius = frame(np.concatenate([m.mesh.verts for m in full]))
        order = [p.name for p in dec.parts]
        by = {p.name: p for p in dec.parts}
        out["programs"] += 1
        for n in range(1, len(order) + 1):
            fa = state_canvas(committed(full, order[:n]), centre, radius, cfg)
            pre = Program(dec.object, dec.polyir_version, dec.palette, dec.budget, [by[x] for x in order[:n]])
            fb = state_canvas(build(pre, cfg), centre, radius, cfg)
            out["prefixes"] += 1
            out["pixels_per_prefix"] = int(fa.size)
            if not np.array_equal(fa, fb):
                out["fold_vs_prefix_build_differ"] += 1
            k = int((fa != full_canvas(committed(full, order[:n]), centre, radius, cfg)).sum())
            if k:
                out["fold_vs_full_pixels"] += k
                out["fold_vs_full_prefixes"] += 1
                if len(out["examples"]) < 10:
                    out["examples"].append([name, n, k])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "examples"}))


if __name__ == "__main__":
    main()
