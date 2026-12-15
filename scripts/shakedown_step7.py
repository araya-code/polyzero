"""Measure step-7 fp32 optimizer-step throughput and bf16 policy NLL parity."""
import argparse
import json
import random
import sys
from itertools import chain, count, islice
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polyzero.config import load_config  # noqa: E402
from polyzero.data.store import Store  # noqa: E402
from polyzero.model.brain import PRESETS  # noqa: E402
from polyzero.model.provenance import provenance  # noqa: E402
from polyzero.model.samples import collate  # noqa: E402
from scripts.train_step7 import batches, evaluate, load, make, param_groups, to  # noqa: E402


def measure(preset, cfg, programs, parity_batch, device, batch, steps, warmup):
    torch.manual_seed(0)
    model = make(preset, cfg).to(device)
    loss_fp32 = evaluate(model, parity_batch, device, len(parity_batch), bf16=False)
    loss_bf16 = evaluate(model, parity_batch, device, len(parity_batch), bf16=True)

    optimizer = torch.optim.AdamW(param_groups(model, 0.05), lr=3e-4, betas=(0.9, 0.95))
    stream = chain.from_iterable(batches(programs, batch, random.Random(epoch)) for epoch in count())
    step_ms = []
    timed_samples = 0
    for step, samples in enumerate(islice(stream, steps)):
        b, y, masks = (to(x, device) for x in collate(samples))
        timed = step >= warmup
        if timed:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        model.loss(b, y, masks)["total"].backward()
        optimizer.step()
        if timed:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step_ms.append(1000 * (perf_counter() - start))
            timed_samples += len(samples)

    return {
        "params": sum(p.numel() for p in model.parameters()),
        "samples_s": 1000 * timed_samples / sum(step_ms),
        "ms_step_mean": float(np.mean(step_ms)),
        "ms_step_p95": float(np.percentile(step_ms, 95)),
        "loss_fp32": loss_fp32,
        "loss_bf16": loss_bf16,
        "rel_diff": abs(loss_bf16 - loss_fp32) / max(abs(loss_fp32), sys.float_info.epsilon),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--presets", default="nano5,nano10,nano15")
    ap.add_argument("--batch", default=64, type=int)
    ap.add_argument("--steps", default=20, type=int)
    ap.add_argument("--warmup", default=3, type=int)
    ap.add_argument("--threads", default=4, type=int)
    ap.add_argument("--split", default="train", choices=("train", "val_a"))
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    presets = [name.strip() for name in args.presets.split(",")]
    if not all(name in PRESETS for name in presets) or len(set(presets)) != len(presets):
        ap.error("--presets must be a comma-separated list of distinct model presets")
    if args.batch < 1 or args.threads < 1:
        ap.error("--batch and --threads must be positive")
    if not 0 <= args.warmup < args.steps:
        ap.error("require 0 <= --warmup < --steps")
    for path in (args.store, args.out):
        resolved = path.resolve()
        if any(
            p.name in {"h1", "h2"} and p.parent.name == "targets"
            for p in (path, *path.parents, resolved, *resolved.parents)
        ):
            ap.error("refusing a held-out target path")

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    cfg = load_config()
    programs, _ = load(Store(args.store), args.split)
    if sum(map(len, programs)) < args.batch:
        ap.error(f"--split {args.split} has fewer than --batch {args.batch} samples")
    parity_batch = list(islice(chain.from_iterable(programs), 64))
    report = {
        "provenance": provenance(store_meta=args.store / "precompute_meta.json"),
        "threads": args.threads,
        "device": str(device),
        "batch": args.batch,
        "presets": {},
    }
    for preset in presets:
        report["presets"][preset] = measure(
            preset, cfg, programs, parity_batch, device, args.batch, args.steps, args.warmup
        )

    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(payload)


if __name__ == "__main__":
    main()
