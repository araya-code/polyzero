"""Step-7 policy training of BrainV1 (advisor review Q5, changes 10-13). One run per --out directory.

  python scripts/train_step7.py --store out/step7/pre --preset nano15 --samples S --out out/step7/runs/nano15_80k
        [--train-limit N] [--device cuda|cpu] [--bf16] [--batch 256] [--lr 3e-4] [--box-h 12] [--resume]

Q5 rules built in: S samples (identical for every trunk and subset: pass the same --samples); eval every 2 % of S on
val-A, keep the best checkpoint by the selection rule (lowest val-A policy NLL per token, summed over the fields the
token uses); early stop after 15 % of S with no improvement; AdamW with no weight decay on norms, biases or
embeddings; checkpoint every 30 min (resume logged); hard stop at box + 10 %. --train-limit selects nested,
cell-balanced subsets. Batches span seeded epochs. Only train and val-A are read; --val-split train is for smoke runs.

Value (LeafHead) training is a separate stage (Q3); this trains the policy + residuals + blueprint.
R5 canaries block at launch or resume and at the end, with background checks at timed checkpoints.
"""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polyzero.config import load_config  # noqa: E402
from polyzero.model.brain_v1 import make  # noqa: E402
from polyzero.model.ckpt import (Checkpoints, SampleStream, add_input_args, checked_store, program_subset,
                               resume_identity, seed_rng, split_records, train_summary, validate_inputs)  # noqa: E402
from polyzero.model.inputs import refuse_held_out  # noqa: E402
from polyzero.model.precompute import index_positions, unpack, unpack_one  # noqa: E402
from polyzero.model.provenance import provenance, require_clean  # noqa: E402
from polyzero.model.samples import collate  # noqa: E402


def load(store, split, limit=0):
    recs = program_subset(split_records(store, "program", split), limit)
    return [unpack(r["step7"], store.arrays(r)) for r in recs], [r["id"] for r in recs]


class PackedSplit:
    """Keep packed features resident and decompress each requested program's canvases at most once per batch."""
    FEATURES = ("parts", "parents", "open", "palette", "rows", "mask_at", "mask_bits")
    CANVASES = ("states", "target")

    def __init__(self, store, records, executor, *, cache_canvases):
        self.store, self.records, self.executor = store, records, executor
        self.offsets = np.cumsum([0, *(rec["step7"]["n_positions"] for rec in records)], dtype=np.int64)
        names = self.FEATURES + self.CANVASES if cache_canvases else self.FEATURES
        self.arrays = [index_positions(store.named_arrays(rec, names)) for rec in records]
        self.cache_canvases = cache_canvases

    def __len__(self):
        return int(self.offsets[-1])

    def collate(self, positions):
        positions = np.asarray(positions)
        programs = np.searchsorted(self.offsets, positions, side="right") - 1
        local_positions = positions - self.offsets[programs]
        samples, canvases = [], {}
        for p, j in zip(programs, local_positions):
            rec, arrays = self.records[p], self.arrays[p]
            if self.cache_canvases:
                canvas = arrays
            else:
                if p not in canvases:
                    canvases[p] = self.store.named_arrays(rec, self.CANVASES)
                canvas = canvases[p]
            samples.append(unpack_one(rec["step7"], arrays, j, canvases=canvas))
        return collate(samples)

    def batches(self, batch):
        future = None
        for k in range(0, len(self), batch):
            positions = range(k, min(k + batch, len(self)))
            next_batch = self.executor.submit(self.collate, positions)
            if future is not None:
                yield future.result()
            future = next_batch
        if future is not None:
            yield future.result()


class PrefetchedStream:
    """Checkpoint the last delivered batch, even with another batch in flight."""

    def __init__(self, split, seed, batch):
        self.split, self.batch = split, batch
        self.stream = SampleStream(range(len(split)), seed, compact=True)
        self.consumed = self.stream.state_dict()
        self.pending = None

    def state_dict(self):
        return self.consumed.copy()

    def load_state_dict(self, state):
        self.stream.load_state_dict(state)
        self.consumed = self.stream.state_dict()
        self.pending = None

    def _submit(self):
        return self.split.executor.submit(self.split.collate, self.stream.take(self.batch))

    def take(self, *, prefetch):
        if self.pending is None:
            self.pending = self._submit()
        tensors = self.pending.result()
        self.consumed = self.stream.state_dict()
        self.pending = self._submit() if prefetch else None
        return tensors


def load_packed(store, split, train_limit, val_limit, executor):
    train = program_subset(split_records(store, "program", "train"), train_limit)
    val = program_subset(split_records(store, "program", split), val_limit)
    if not val or any(not r["step7"]["n_positions"] for r in val):
        raise ValueError("validation split is empty or has programs without positions")
    return (PackedSplit(store, train, executor, cache_canvases=False),
            PackedSplit(store, val, executor, cache_canvases=True), [r["id"] for r in train])


def vmhwm_kib():
    with open("/proc/self/status") as status:
        return next(int(line.split()[1]) for line in status if line.startswith("VmHWM:"))


def param_groups(model, wd):
    decay, no = [], []
    for name, p in model.named_parameters():
        if name.startswith("leaf.") or name == "value_q":  # the value stage (train_value_step7) trains these
            continue
        leaf = name.rsplit(".", 1)[-1]
        if p.ndim < 2 or "norm" in name or leaf == "bias" or isinstance(_owner(model, name), torch.nn.Embedding) \
                or name in ("summary", "null", "viewmask") or ".pos" in name or "res_vec" in name:
            no.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no, "weight_decay": 0.0}]


def _owner(model, name):
    mod = model
    for part in name.split(".")[:-1]:
        mod = getattr(mod, part) if not part.isdigit() else mod[int(part)]
    return mod


def to(b, dev):
    if isinstance(b, dict):
        return {k: to(v, dev) for k, v in b.items()}
    if isinstance(b, tuple):
        return tuple(to(v, dev) for v in b)
    return b.to(dev) if torch.is_tensor(b) else b


def batches(programs, batch, rng):
    idx = [(p, j) for p, prog in enumerate(programs) for j in range(len(prog))]
    rng.shuffle(idx)
    for k in range(0, len(idx) - batch + 1, batch):
        yield [programs[p][j] for p, j in idx[k:k + batch]]


@torch.no_grad()
def evaluate(model, val, dev, batch, bf16, *, exclude_role_from_nll=False):
    """Mean teacher-forced policy NLL, with the D59 role exclusion for R6 when requested."""
    if not val:
        raise ValueError("validation split has no positions")
    model.eval()
    tot, n = 0.0, 0
    loss_kwargs = {"exclude_role_from_nll": True} if exclude_role_from_nll else {}
    evaluation_batches = (val.batches(batch) if isinstance(val, PackedSplit)
                          else (collate(val[k:k + batch]) for k in range(0, len(val), batch)))
    for b, y, m in evaluation_batches:
        b, y, m = to(b, dev), to(y, dev), to(m, dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            out = model.loss(b, y, m, **loss_kwargs)
        tot += float(out["per_token_nll"].sum())
        n += len(out["per_token_nll"])
    model.train()
    score = tot / n
    if not math.isfinite(score):
        raise ValueError("non-finite validation NLL")
    return score


class Canaries:
    """R5 checks through scripts/canary_check.py (a subprocess: the GPU hidden, its own CPU workers)."""
    ENV = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": "", "PYTHONHASHSEED": "0"}
    # The group also exits if the trainer is killed before Python cleanup can run.
    CHILD = """
import ctypes
import os
import runpy
import signal
import sys

def stop(signum, frame):
    os.killpg(os.getpgrp(), signal.SIGKILL)

signal.signal(signal.SIGTERM, stop)
parent = int(sys.argv.pop(1))
PR_SET_PDEATHSIG = 1
if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), "could not set the canary parent-death signal")
if os.getppid() != parent:
    stop(None, None)
sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name="__main__")
"""

    def __init__(self, a, out, emit):
        self.a, self.out, self.emit = a, out, emit
        self.n = len(list(out.glob("canary_*.json")))
        self.proc = None

    def __enter__(self):
        self.previous_term = signal.signal(signal.SIGTERM, self._interrupt)
        return self

    @staticmethod
    def _interrupt(signum, frame):
        raise SystemExit(128 + signum)

    def __exit__(self, *exc):
        try:
            if self.proc is not None:
                self._stop(self.proc)
        finally:
            signal.signal(signal.SIGTERM, self.previous_term)

    @staticmethod
    def _stop(proc):
        # Stop the canary and its worker pool, including after an interrupted wait.
        def send(sig):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass

        send(signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            send(signal.SIGKILL)
            proc.wait()

    def start(self, tag):
        if self.a.no_canaries or self.proc is not None:
            return
        cmd = [sys.executable, "-W", "ignore", "-c", self.CHILD, str(os.getpid()),
               str(ROOT / "scripts" / "canary_check.py"),
               "--canaries", self.a.canaries, "--sha", self.a.canaries_sha, "--workers", str(self.a.canary_workers)]
        if self.a.canaries_smoke_good_only:
            cmd.append("--smoke-good-only")
        self.n += 1
        self.file, self.tag = self.out / f"canary_{self.n:03d}_{tag}.json", tag
        with self.file.open("x") as output:
            self.proc = subprocess.Popen(cmd, stdout=output, env={**os.environ, **self.ENV}, start_new_session=True)
        self.emit(event="canary_start", tag=tag)

    def collect(self, wait=False):
        if self.proc is None or (not wait and self.proc.poll() is None):
            return
        rc = self.proc.wait()
        if rc:
            self._stop(self.proc)
        self.proc = None
        self._verdict(rc, self.file, self.tag)

    def blocking(self, tag):
        if self.a.no_canaries:
            self.emit(event="canary", tag=tag, ok=None, note="no canaries: smoke run")
            return
        self.collect(wait=True)
        self.start(tag)
        self.collect(wait=True)

    def _verdict(self, rc, file, tag):
        try:
            r = json.loads(file.read_text())
        except (OSError, ValueError):
            r = {"ok": False, "misses": ["no result"]}
        ok = rc == 0 and r.get("ok") is True
        self.emit(event="canary", tag=tag, ok=ok, n=r.get("n"), misses=len(r.get("misses", [])),
                  seconds=r.get("seconds"), smoke=r.get("smoke", False))
        if not ok:
            self.emit(event="canary_miss", tag=tag, misses=r.get("misses", [])[:5])
            raise SystemExit(4)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--preset", required=True)
    ap.add_argument("--samples", type=int, required=True, help="S: total training samples (positions)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--loader", choices=["packed", "dicts"], default="packed")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.02, help="share of S")
    ap.add_argument("--box-h", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fixed-steps", action="store_true", help="run the full budget for a rate probe")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--val-split", default="val_a", choices=["val_a", "train"], help="train: smoke tests only")
    ap.add_argument("--canaries")
    ap.add_argument("--canaries-sha")
    ap.add_argument("--canaries-smoke-good-only", action="store_true", help="smoke datasets with no bad canaries")
    ap.add_argument("--canary-workers", type=int, default=4)
    ap.add_argument("--ck-every-s", type=float, default=1800.0, help="checkpoint interval (smoke tests shorten it)")
    ap.add_argument("--no-canaries", action="store_true", help="smoke only: needs --val-split train")
    add_input_args(ap)
    a = ap.parse_args(argv)
    refuse_held_out(a.store, a.out, a.canaries, a.manifest, a.programs)
    out = Path(a.out)
    with Checkpoints(out, a.resume, "policy") as ckpt, (out / "log.jsonl").open("a") as log, ExitStack() as stack:
        train_run(a, ckpt, log, stack)


def train_run(a, ckpt, log, stack):
    def emit(**row):
        row["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        log.write(json.dumps(row, allow_nan=False) + "\n")
        log.flush()
        print(json.dumps(row, allow_nan=False), flush=True)

    store = checked_store(a.store, "precompute_meta.json")
    validate_inputs(a, store)
    if a.val_split == "val_a":
        require_clean()
    meta_path = store.root / "precompute_meta.json"
    prov = dict(provenance(store_meta=meta_path, canaries=a.canaries), seed=a.seed,
                device=a.device, dtype="bf16" if a.bf16 else "fp32")
    if a.loader == "packed":
        executor = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        train, val, train_ids = load_packed(store, a.val_split, a.train_limit, a.val_limit, executor)
        stream = PrefetchedStream(train, a.seed * 1000, a.batch)
        train_positions = len(train)
    else:
        train, train_ids = load(store, "train", a.train_limit)
        val_progs, _ = load(store, a.val_split, a.val_limit)
        if not val_progs or any(not prog for prog in val_progs):
            raise ValueError("validation split is empty or has programs without positions")
        val = [sample for prog in val_progs for sample in prog]
        stream = SampleStream([sample for prog in train for sample in prog], a.seed * 1000)
        train_positions = len(stream.samples)
    train_info = train_summary(train_ids)
    identity = resume_identity(a, prov, train_info, ROOT, store_index=store.root / "index.jsonl")
    canary = stack.enter_context(Canaries(a, ckpt.path, emit))
    canary.blocking("resume" if a.resume else "launch")
    seed_rng(a.seed)
    dev = torch.device(a.device)
    model = make(a.preset, load_config()).to(dev)
    opt = torch.optim.AdamW(param_groups(model, a.wd), lr=a.lr, betas=(0.9, 0.95))
    steps = a.samples // a.batch
    warm = max(1, int(a.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    state = ckpt.restore(identity, model, opt, sched, stream)
    if state is None:
        state = {"step": 0, "best": None, "best_step": 0, "wall": 0.0, "done": False}
        emit(event="start", preset=a.preset, samples=a.samples, batch=a.batch, lr=a.lr, wd=a.wd, bf16=a.bf16,
             device=str(dev), loader=a.loader, train_positions=train_positions, val_positions=len(val), **train_info,
             store_meta=json.loads(meta_path.read_text()), params=sum(p.numel() for p in model.parameters()),
             argv=sys.argv, provenance=prov)
    else:
        emit(event="resume", provenance=prov, loader=a.loader, samples=state["step"] * a.batch,
             **state, **stream.state_dict())
    every, patience = max(1, steps // 50), max(1, int(0.15 * steps))
    box = a.box_h * 3600 * 1.1
    t0, last_ck = time.monotonic() - state["wall"], time.monotonic()
    state.setdefault("train_s", 0.0)
    while not state["done"]:
        if time.monotonic() - t0 > box:
            emit(event="box_overrun", step=state["step"])
            state["done"] = True
            break
        step_start = time.monotonic()
        st = state["step"] + 1
        evaluating = st % every == 0 or st == steps
        if a.loader == "packed":
            b, y, m = stream.take(prefetch=not evaluating)
        else:
            b, y, m = collate(stream.take(a.batch))
        b, y, m = to(b, dev), to(y, dev), to(m, dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.bf16):
            o = model.loss(b, y, m)
        if not torch.isfinite(o["total"]):
            emit(event="nan", step=state["step"])
            raise SystemExit(3)
        opt.zero_grad(set_to_none=True)
        o["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        state["step"] = st
        best = None
        state["done"] = st == steps
        if evaluating and dev.type == "cuda":
            torch.cuda.synchronize(dev)
        state["train_s"] += time.monotonic() - step_start
        if evaluating:
            canary.collect()
            try:
                v = evaluate(model, val, dev, a.batch, bf16=False)
            except ValueError as exc:
                if a.fixed_steps and a.bf16 and "non-finite" in str(exc):
                    emit(event="nan", step=st)
                    raise SystemExit(3) from exc
                raise
            better = state["best"] is None or v < state["best"]
            if better:
                state["best"], state["best_step"] = v, st
                best = {"val_nll": v, "preset": a.preset, "provenance": prov}
            emit(event="eval", step=st, samples=st * a.batch, val_nll_per_token=round(v, 5), best=better,
                 exact_val_nll=v, train_s=state["train_s"], train_total=round(float(o["total"].detach()), 5), lr=sched.get_last_lr()[0],
                 wall_s=round(time.monotonic() - t0, 1), vmhwm_kib=vmhwm_kib())
            if not a.fixed_steps and st - state["best_step"] >= patience:
                emit(event="early_stop", step=st, best_step=state["best_step"])
                state["done"] = True
        timed = not state["done"] and time.monotonic() - last_ck > a.ck_every_s
        if timed:
            canary.collect()
        if best is not None or timed:
            state["wall"] = time.monotonic() - t0
            ckpt.save(identity, model, opt, sched, stream, state, dev, best)
        if timed:
            canary.start(f"step{st}")
            last_ck = time.monotonic()
    state["wall"] = time.monotonic() - t0
    canary.blocking("end")
    ckpt.save(identity, model, opt, sched, stream, state, dev, certify=a.val_split == "val_a")
    emit(event="end", samples=state["step"] * a.batch, **state, **stream.state_dict())


if __name__ == "__main__":
    main()
