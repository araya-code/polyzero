"""Step-7 change 7 (advisor review 15 Dec): the p48 regression report with the real step-7 architecture.

Re-times STOP C's chosen p48 row (D52 STOP C re-measure: scalar-arm masked leaf build from out/stopc2/leaf_masked.json,
Rust raster keys, leaf render v2, views 4, grid 4, beam 8, K 16, shared LeafHead, fp32, CPU-4) in ONE process for two
architectures:
  old  PolyBrain (brain.py) exactly as stopc2: per valued child = leaf build + leaf render + rgb diff + part encode
       (stub) + (canvas CNN + LeafHead)/K + trunk/K;
  v1   BrainV1 (brain_v1.py), the changed flags (docs/m2/p48_regression.md, written before the run):
       (a) real part features: polyzero.model.part_features on the example's largest part (numpy, from built meshes)
           + PartEncoder, one per child;
       (b) the open-part GRU step (token embedding + GRUCell) on a real token, one per child;
       (c) committed-only canvas: the leaf render, rgb diff and canvas CNN only for children that commit a part
           (POSE), at the position-class mix of the sibling harness (leaf_masked.json classes); other children reuse
           the parent's canvas tokens;
       (d) LeafHead memory one token longer (the open-part token);
       (e) trunk = BrainV1 forward at batch = beam + the full conditional head pass (token head + every field head
           of the table, an upper bound on one expansion's policy), per expansion.
Report only (R14): the bar is the advisor's: nano15 v1 < 328 valued/s on the worse model -> advisor before any
training; the trunk is never re-chosen silently. Run alone, load < 1 (scripts/ops/p48_regression.sh).
"""
import argparse
import json
import os
import platform
import sys
import uuid
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from nano_spike_v1 import examples, leaf_render_rows, render_rows, timed  # noqa: E402

from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.ir.schema import Program  # noqa: E402
from polyzero.kernel import build  # noqa: E402
from polyzero.model import fields as F  # noqa: E402
from polyzero.model.brain import PRESETS, PolyBrain, example_inputs, n_params  # noqa: E402
from polyzero.model.brain_v1 import BrainV1  # noqa: E402
from polyzero.model.leaf import LeafHead  # noqa: E402
from polyzero.model.part_features import N_IN, part_features  # noqa: E402
from polyzero.model.samples import program_samples  # noqa: E402


def v1_batch(m, beam, parts, g):
    v, r = m.views, m.res
    return {"parts": torch.randn(beam, parts, N_IN, generator=g), "part_pad": torch.zeros(beam, parts, dtype=torch.bool),
            "parents": torch.randint(-1, parts, (beam, parts), generator=g), "open_feat": torch.randn(beam, N_IN, generator=g),
            "open_state": torch.randn(beam, m.d, generator=g),
            "state": torch.randint(0, 7, (beam, v, r, r), generator=g, dtype=torch.uint8),
            "target": torch.randint(0, 7, (beam, v, r, r), generator=g, dtype=torch.uint8),
            "palette": torch.rand(beam, 8, 3, generator=g), "pal_pad": torch.zeros(beam, 8, dtype=torch.bool),
            "budget": torch.zeros(beam, dtype=torch.long), "logd": torch.zeros(beam, 1)}


def heads_pass(m, s):
    out = [m.token_head(s)]
    for typ in F.TYPES:
        h = m.field_state(s, typ)
        for ty, key, _, _, _ in m.specs:
            if ty == typ:
                out.append(m.field_logits(h, typ, key, torch.zeros(len(s), dtype=torch.long)
                                          if key.endswith(".fine") else None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--presets", nargs="+", default=["nano5", "nano10", "nano15"])
    ap.add_argument("--parts", type=int, default=48)
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--children", type=int, default=16)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--leaf-build", default="out/stopc2/leaf_masked.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if torch.cuda.is_available():
        raise SystemExit("refusing: hide the GPU")
    out = ROOT / a.out
    if out.exists():
        raise SystemExit(f"{out} exists (one run per file)")
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    cfg = load_config()
    run_id = uuid.uuid4().hex[:12]
    env = (f"python {platform.python_version()} torch {torch.__version__} threads {torch.get_num_threads()} "
           f"{platform.platform()} load {os.getloadavg()[0]:.2f}")
    print(env, "run", run_id, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    f = out.open("w")

    def emit(row):
        row.update(run_id=run_id, env=env)
        f.write(json.dumps(row) + "\n")
        f.flush()

    from polyzero import native as _nat
    from polyzero.kernel import scalar_arm as _sca
    emit({"kind": "provenance", "leaf_arm": "scalar", "native_raster": "rust", **_nat.provenance(), **_sca.provenance()})
    lb = json.loads((ROOT / a.leaf_build).read_text())
    assert lb["rule"] == "empirical" and lb["mask"] and lb["native"] == "scalar"
    K, B, vn, grid, res = a.children, a.beam, 4, 4, 64
    g = torch.Generator().manual_seed(0)
    for path in examples(cfg):
        row = lb[path.stem]
        assert not row["arm"]["arm_not_identical"] and not row["mask"]["arm_wmax_not_identical"]
        build_s = (row["arm"]["arm_ms_per_child"] + row["mask"]["arm_mask_ms_per_child"]) / 1e3
        cls = row["classes"]
        pose_share = cls["pose"]["children"] / sum(c["children"] for c in cls.values())
        r = render_rows(cfg, path, res, vn, a.reps)
        leafr = {x["children"]: x for x in leaf_render_rows(cfg, path, res, vn, [K], a.reps, True, True)}[K]
        assert leafr["v2_equal_v1"] and leafr["composite_mismatch_pixels"] == 0
        render_s = leafr["leaf_render_per_child_s"]
        prog = ir.load(path)
        built = build(prog, cfg)
        big = max(prog.parts, key=lambda p: sum(len(m.mesh.faces) for m in built
                                                if m.name.split(".mirror_")[0] == p.name))
        one = Program(prog.object, prog.polyir_version, prog.palette, prog.budget, [big])
        one_built = [m for m in built if m.name.split(".mirror_")[0] == big.name]  # the posed part + its twins
        allv = np.concatenate([m_.mesh.verts for m_ in built])
        c0, d0 = (allv.max(0) + allv.min(0)) / 2, float(np.linalg.norm(allv.max(0) - allv.min(0)))
        if big.parent is not None:
            big = type(big)(**{**big.__dict__, "parent": None})
            one = Program(prog.object, prog.polyir_version, prog.palette, prog.budget, [big])
        feat_s = timed(lambda: part_features(one, one_built, centre=c0, d=d0), a.reps)
        samples, _ = program_samples(prog, cfg)
        tok_rows = next(s["open_rows"][-1] for s in samples if len(s["open_rows"]) > 1)
        for preset in a.presets:
            d, layers, heads = PRESETS[preset]
            old = PolyBrain(cfg, d, layers, heads, views=vn, res=res, grid=grid).eval()
            v1 = BrainV1(cfg, d, layers, heads).eval()
            head = LeafHead(d, heads).eval()
            with torch.inference_mode():
                enc_old = timed(lambda: old.parts(torch.randn(1, old.parts.n_in)), a.reps)
                xo = example_inputs(old, B, a.parts)
                trunk_old = timed(lambda: old(*xo), a.reps) / B
                qc = torch.randn(K, vn * 6, res, res)
                cnn = timed(lambda: old.canvas(qc), a.reps)
                cnn_v1 = timed(lambda: v1.canvas(qc), a.reps)
                mem_old = torch.randn(1, 2 + a.parts + grid * grid + old.cond + 8, d)
                mem_v1 = torch.randn(1, 2 + a.parts + 1 + grid * grid + 3 + 8, d)
                q = torch.randn(K, 2 + grid * grid, d)
                hd_old = timed(lambda: head.forward_shared(q, head.memory_kv(mem_old)), a.reps)
                hd_v1 = timed(lambda: head.forward_shared(q, head.memory_kv(mem_v1)), a.reps)
                xb = v1_batch(v1, B, a.parts, g)
                trunk_v1 = timed(lambda: heads_pass(v1, v1(xb)[0]), a.reps) / B
                enc_v1 = timed(lambda: v1.parts(torch.randn(1, N_IN)), a.reps)
                st = torch.zeros(d)
                gru = timed(lambda: v1.open_step(st, tok_rows), a.reps)
            o_old = build_s + render_s + r["rgb_diff"] + enc_old
            per_old = o_old + (cnn + hd_old) / K + trunk_old / K
            o_v1 = build_s + feat_s + enc_v1 + gru + pose_share * (render_s + r["rgb_diff"])
            per_v1 = o_v1 + (pose_share * cnn_v1 + hd_v1) / K + trunk_v1 / K
            rec = {"kind": "p48", "example": path.stem, "preset": preset, "parts": a.parts, "beam": B, "children": K,
                   "pose_share": round(pose_share, 4), "build_s": build_s, "leaf_render_s": render_s,
                   "rgb_diff_s": r["rgb_diff"], "features_s": feat_s, "gru_s": gru, "enc_old_s": enc_old,
                   "enc_v1_s": enc_v1, "cnn_s": cnn, "cnn_v1_s": cnn_v1, "head_old_s": hd_old, "head_v1_s": hd_v1,
                   "trunk_old_per_expansion_s": trunk_old, "trunk_v1_per_expansion_s": trunk_v1,
                   "params_old": n_params(old), "params_v1": n_params(v1),
                   "old_valued_per_s": round(1 / per_old, 1), "v1_valued_per_s": round(1 / per_v1, 1)}
            emit(rec)
            print(f"{path.stem} {preset}: old {1 / per_old:6.1f}/s  v1 {1 / per_v1:6.1f}/s  (features "
                  f"{feat_s * 1e3:.3f} ms, gru {gru * 1e3:.3f} ms, trunk v1 {trunk_v1 * 1e3:.2f} vs "
                  f"{trunk_old * 1e3:.2f} ms/expansion, pose share {pose_share:.2f})", flush=True)
    f.close()


if __name__ == "__main__":
    main()
