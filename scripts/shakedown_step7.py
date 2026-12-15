"""Measure step-7 training throughput and initial-weight policy NLL parity.

The timed step mirrors train_step7.main's loop from batch retrieval through
AdamW, including collation, device transfer, and gradient clipping.
"""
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


def measure_throughput(preset, cfg, programs, device, batch, steps, warmup, dtype):
    torch.manual_seed(0)
    model = make(preset, cfg).to(device)
    optimizer = torch.optim.AdamW(param_groups(model, 0.05), lr=3e-4, betas=(0.9, 0.95))
    stream = chain.from_iterable(batches(programs, batch, random.Random(epoch)) for epoch in count())
    bf16 = dtype == "bf16"
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    step_ms = []
    compute_s = 0.0
    timed_samples = 0
    for step in range(steps):
        timed = step >= warmup
        if cuda and step == warmup:
            torch.cuda.synchronize(device)
        if timed:
            start = perf_counter()
        samples = next(stream)
        b, y, masks = collate(samples)
        b, y, masks = to(b, device), to(y, device), to(masks, device)
        if timed:
            if cuda:
                torch.cuda.synchronize(device)
            compute_start = perf_counter()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            loss = model.loss(b, y, masks)["total"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite training loss for {preset} {dtype} at step {step + 1}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if timed:
            if cuda:
                torch.cuda.synchronize(device)
            end = perf_counter()
            step_ms.append(1000 * (end - start))
            compute_s += end - compute_start
            timed_samples += len(samples)

    return {
        "samples_s": 1000 * timed_samples / sum(step_ms),
        "samples_s_compute": timed_samples / compute_s,
        "ms_step_mean": float(np.mean(step_ms)),
        "ms_step_p95": float(np.percentile(step_ms, 95)),
        "peak_memory_mb": torch.cuda.max_memory_allocated(device) / 1_000_000 if cuda else None,
    }


def measure_parity(preset, cfg, parity_batch, device):
    torch.manual_seed(0)
    model = make(preset, cfg).to(device)
    loss_fp32 = evaluate(model, parity_batch, device, len(parity_batch), bf16=False)
    loss_bf16 = evaluate(model, parity_batch, device, len(parity_batch), bf16=True)
    return {
        "params": sum(p.numel() for p in model.parameters()),
        "loss_fp32": loss_fp32,
        "loss_bf16": loss_bf16,
        "rel_diff": abs(loss_bf16 - loss_fp32) / max(abs(loss_fp32), sys.float_info.epsilon),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--presets", default="nano5,nano10,nano15")
    ap.add_argument("--dtypes", default="fp32,bf16", help="comma-separated throughput dtypes")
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
    dtypes = [name.strip() for name in args.dtypes.split(",")]
    if not all(name in ("fp32", "bf16") for name in dtypes) or len(set(dtypes)) != len(dtypes):
        ap.error("--dtypes must be a comma-separated list of distinct dtypes from fp32,bf16")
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
        row = measure_parity(preset, cfg, parity_batch, device)
        for dtype in dtypes:
            row[dtype] = measure_throughput(
                preset, cfg, programs, device, args.batch, args.steps, args.warmup, dtype
            )
        report["presets"][preset] = row

    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(payload)


if __name__ == "__main__":
    main()
