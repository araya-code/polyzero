"""M2 step 3: Nano latency spike (D34 §3.4; advisor 13 Dec: APPROVE WITH CHANGES). Random weights; CPU, GPU hidden.
  CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= python scripts/nano_spike.py --threads 4 \
      [--out out/m2/nano_spike.jsonl]
Rows per preset (nano5/10/15) x canvas res (64, 128) x part tokens (48, 96) x batch (1..32) x kind:
  net_leaf_per_s   the network alone (batch / median forward time);
  e2e_leaf_per_s   a whole leaf: 1 / (render of 6 views of the example program at res + RGB/difference images
                   + the encoder for the one changed part + forward time / batch); rendering is per leaf (not batched).
Kinds: torch fp32 (decides), torch dynamic int8 (Linear only; informative). ONNX Runtime rows (fp32/int8) come from a
separate venv after D29/D14 sign-off; without them the size ruling uses torch fp32. int8 agreement on random weights
is reported only (near-uniform logits make it noise); int8 is accepted only on trained weights (step 4).
Nano = the largest preset with e2e >= 400 leaf/s on 4 cores at some batch <= 32. Needs an idle machine; use the D44
CPU-4 method (GPU hidden, OMP/threads 4, interop 1, nothing else running)."""
import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.kernel import build  # noqa: E402
from polyzero.model.brain import PRESETS, example_inputs, make, n_params  # noqa: E402
from polyzero.render import camera_rig, channels, frame, rasterise, triangle_soup  # noqa: E402

TARGET = 400.0


class NoFastPath(torch.nn.Module):
    """Runs a dynamic-int8 copy with the MHA fast path off (its check reads Linear.weight, a method once quantized)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, *x):
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            return self.m(*x)
        finally:
            torch.backends.mha.set_fastpath_enabled(True)


def timed(fn, reps, warm=3):
    for _ in range(warm):
        fn()
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def leaf_overhead(cfg, res, model, reps, program="examples/well.yaml"):
    """Median seconds per leaf outside the network: 6-view render + RGB + difference image + one part encode."""
    p = ir.load(ROOT / program)
    soup = triangle_soup(build(p, cfg))
    views = camera_rig(cfg, *frame(soup["verts"].reshape(-1, 3)))[:6]  # 6 of the Judge rig (timing stand-in)
    pal = torch.rand(len(p.palette), 3)
    target = torch.rand(6, res, res, 3)
    feat = torch.randn(1, model.parts.n_in)

    def one():
        depth, tri = rasterise(soup, views, res, cfg)
        ch = channels(soup, depth, tri)
        rgb = pal[ch["colour"].clamp(min=0).cpu()]
        torch.cat([rgb, rgb - target], -1)
        model.parts(feat)

    with torch.inference_mode():
        return timed(one, reps)


def agreement(a, b):
    """Min per-axis top-1 agreement over the policy fields and the pointer; value MAE."""
    agree = []
    for f, x in a["policy"].items():
        agree.append((x.argmax(-1) == b["policy"][f].argmax(-1)).float().mean().item())
    agree.append((a["pointer"].argmax(1) == b["pointer"].argmax(1)).float().mean().item())
    return min(agree), (a["value"] - b["value"]).abs().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--presets", nargs="+", default=list(PRESETS))
    ap.add_argument("--res", type=int, nargs="+", default=[64, 128])
    ap.add_argument("--parts", type=int, nargs="+", default=[48, 96])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", default="out/m2/nano_spike.jsonl")
    a = ap.parse_args()
    if torch.cuda.is_available():
        raise SystemExit("refusing: hide the GPU (CUDA/HIP/ROCR_VISIBLE_DEVICES empty); the spike is CPU only")
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    cfg = load_config()
    env = (f"python {platform.python_version()} torch {torch.__version__} threads {torch.get_num_threads()} "
           f"interop {torch.get_num_interop_threads()} {platform.platform()} load {os.getloadavg()[0]:.2f}")
    print(env, flush=True)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    best = {}
    with out.open("a") as f:
        for preset in a.presets:
            for res in a.res:
                fp32 = make(preset, cfg, res).eval()
                int8 = NoFastPath(torch.ao.quantization.quantize_dynamic(fp32, {torch.nn.Linear}, dtype=torch.qint8))  # a copy
                params, over = n_params(fp32), leaf_overhead(cfg, res, fp32, a.reps)
                print(f"{preset} {params / 1e6:.2f}M res {res}: leaf overhead {over * 1000:.2f} ms", flush=True)
                for parts in a.parts:
                    chk = example_inputs(fp32, 256, parts, torch.Generator().manual_seed(1))
                    with torch.inference_mode():
                        agree, mae = agreement(fp32(*chk), int8(*chk))
                    for batch in a.batches:
                        x = example_inputs(fp32, batch, parts)
                        for kind, m in (("fp32", fp32), ("int8", int8)):
                            with torch.inference_mode():
                                sec = timed(lambda: m(*x), a.reps)
                            net, e2e = batch / sec, 1.0 / (over + sec / batch)
                            row = {"preset": preset, "params": params, "res": res, "parts": parts, "batch": batch,
                                   "kind": kind, "net_leaf_per_s": round(net, 1), "e2e_leaf_per_s": round(e2e, 1),
                                   "forward_s": round(sec, 5), "overhead_s": round(over, 5), "threads": a.threads,
                                   "int8_top1_min_random": round(agree, 4), "int8_value_mae_random": round(mae, 5),
                                   "env": env}
                            f.write(json.dumps(row) + "\n")
                            f.flush()
                            print(f"  parts {parts} batch {batch:2d} {kind}: net {net:8.1f}  e2e {e2e:7.1f} leaf/s",
                                  flush=True)
                            key = (preset, res, parts, kind)
                            best[key] = max(best.get(key, 0.0), e2e)
    for res in a.res:
        for parts in a.parts:
            for kind in ("fp32", "int8"):
                ok = [p for p in a.presets if best.get((p, res, parts, kind), 0) >= TARGET]
                print(f"res {res} parts {parts} {kind}: e2e >= {TARGET:g} leaf/s: {ok} -> Nano {ok[-1] if ok else None}"
                      + ("" if kind == "fp32" else "  (informative)"))


if __name__ == "__main__":
    main()
