"""Step-7 policy training of BrainV1 (advisor review Q5, changes 10-13). One run per --out directory.

  python scripts/train_step7.py --store out/step7/pre --preset nano15 --samples S --out out/step7/runs/nano15_80k
        [--train-limit N] [--device cuda|cpu] [--bf16] [--batch 256] [--lr 3e-4] [--box-h 12] [--resume]

Q5 rules built in: S samples (identical for every trunk and subset: pass the same --samples); eval every 2 % of S on
val-A, keep the best checkpoint by the selection rule (lowest val-A policy NLL per token, summed over the fields the
token uses); early stop after 15 % of S with no improvement; AdamW with no weight decay on norms, biases or
embeddings; checkpoint every 30 min (resume logged); hard stop at box + 10 %. --train-limit takes the first N train
programs in store order (the 10k/20k/40k subsets: the same order for every trunk). Data: every (program, position)
once per epoch, shuffled (seeded). Never test, val-B, held-out or H sets: only splits train and val_a are read.
Value (LeafHead) training is a separate stage (Q3); this trains the policy + residuals + blueprint.

Canaries (R5, review item 11): scripts/canary_check.py with --canaries / --canaries-sha (the dataset meta's sha):
blocking at launch (and at resume) and at the end; at every 30-min checkpoint a check starts in a background process
(GPU hidden, 4 workers), collected at the next checkpoint or the end, so the trainer never waits on it. A miss exits 4.
The end check runs after the last checkpoint, so every saved checkpoint lies between two passing checks.
--no-canaries is for smoke runs only (it requires --val-split train: such a run never counts).
"""
import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polyzero.config import load_config  # noqa: E402
from polyzero.data.store import Store  # noqa: E402
from polyzero.model.brain_v1 import make  # noqa: E402
from polyzero.model.precompute import unpack  # noqa: E402
from polyzero.model.provenance import provenance, require_clean  # noqa: E402
from polyzero.model.samples import collate  # noqa: E402


def load(store, split, limit=0):
    recs = [r for r in store.records("program") if r["split"] == split]
    if limit:
        recs = recs[:limit]
    return [unpack(r["step7"], store.arrays(r)) for r in recs], [r["id"] for r in recs]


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
def evaluate(model, val, dev, batch, bf16):
    model.eval()
    tot, n = 0.0, 0
    for k in range(0, len(val), batch):
        b, y, m = collate(val[k:k + batch])
        b, y, m = to(b, dev), to(y, dev), to(m, dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
            out = model.loss(b, y, m)
        tot += float(out["per_token_nll"].sum())
        n += len(out["per_token_nll"])
    model.train()
    return tot / max(n, 1)


class Canaries:
    """R5 checks through scripts/canary_check.py (a subprocess: the GPU hidden, its own CPU workers)."""
    ENV = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": "", "PYTHONHASHSEED": "0"}

    def __init__(self, a, out, emit):
        self.a, self.out, self.emit, self.proc, self.tag, self.n = a, out, emit, None, None, 0

    def _cmd(self):
        c = [sys.executable, "-W", "ignore", str(ROOT / "scripts" / "canary_check.py"), "--canaries", self.a.canaries,
             "--sha", self.a.canaries_sha, "--workers", str(self.a.canary_workers)]
        return c + (["--smoke-good-only"] if self.a.canaries_smoke_good_only else [])

    def start(self, tag):
        if self.a.no_canaries or self.proc is not None:
            return
        self.n += 1
        self.tag, self.file = tag, self.out / f"canary_{self.n:03d}_{tag}.json"
        self.proc = subprocess.Popen(self._cmd(), stdout=self.file.open("w"), stderr=subprocess.DEVNULL,
                                     env={**os.environ, **self.ENV})

    def collect(self, wait):
        if self.proc is None or (not wait and self.proc.poll() is None):
            return
        rc = self.proc.wait()
        self.proc = None
        self._verdict(rc, self.file, self.tag)

    def blocking(self, tag):
        if self.a.no_canaries:
            self.emit(event="canary", tag=tag, ok=None, note="no canaries: smoke run")
            return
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--preset", required=True)
    ap.add_argument("--samples", type=int, required=True, help="S: total training samples (positions)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.02, help="share of S")
    ap.add_argument("--box-h", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--val-split", default="val_a", choices=["val_a", "train"], help="train: smoke tests only")
    ap.add_argument("--canaries")
    ap.add_argument("--canaries-sha")
    ap.add_argument("--canaries-smoke-good-only", action="store_true", help="smoke datasets with no bad canaries")
    ap.add_argument("--canary-workers", type=int, default=4)
    ap.add_argument("--ck-every-s", type=float, default=1800.0, help="checkpoint interval (smoke tests shorten it)")
    ap.add_argument("--no-canaries", action="store_true", help="smoke only: needs --val-split train")
    a = ap.parse_args()
    if a.no_canaries and a.val_split != "train":
        raise SystemExit("--no-canaries is for smoke runs only (--val-split train)")
    if not a.no_canaries and not (a.canaries and a.canaries_sha):
        raise SystemExit("R5: give --canaries and --canaries-sha")
    out = Path(a.out)
    log_path = out / "log.jsonl"
    if out.exists() and not a.resume:
        raise SystemExit(f"{out} exists (use --resume to continue that run)")
    out.mkdir(parents=True, exist_ok=True)
    log = log_path.open("a")

    def emit(**row):
        row["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)

    if a.val_split == "val_a":
        require_clean()  # a real run (R11); --val-split train runs are smoke only
    prov = dict(provenance(store_meta=Path(a.store) / "precompute_meta.json", canaries=a.canaries), seed=a.seed,
                device=a.device, dtype="bf16" if a.bf16 else "fp32")
    canary = Canaries(a, out, emit)
    canary.blocking("launch")
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    cfg = load_config()
    store = Store(a.store)
    meta = json.loads((Path(a.store) / "precompute_meta.json").read_text())
    train, train_ids = load(store, "train", a.train_limit)
    val, _ = load(store, a.val_split, a.val_limit)
    val = [s for prog in val for s in prog]
    model = make(a.preset, cfg).to(dev)
    opt = torch.optim.AdamW(param_groups(model, a.wd), lr=a.lr, betas=(0.9, 0.95))
    steps = a.samples // a.batch
    warm = max(1, int(a.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    state = {"step": 0, "epoch": 0, "best": math.inf, "best_step": 0, "wall": 0.0}
    ck = out / "last.pt"
    if a.resume and ck.exists():
        z = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(z["model"]), opt.load_state_dict(z["opt"]), sched.load_state_dict(z["sched"])
        state = z["state"]
        emit(event="resume", provenance=prov, **state)
    else:
        ids_sha = hashlib.sha256("\n".join(train_ids).encode()).hexdigest()
        emit(event="start", preset=a.preset, samples=a.samples, batch=a.batch, lr=a.lr, wd=a.wd, bf16=a.bf16,
             device=str(dev), train_programs=len(train), train_positions=sum(map(len, train)),
             val_positions=len(val), train_ids_sha256=ids_sha, store_meta=meta, params=sum(p.numel() for p in
             model.parameters()), argv=sys.argv, provenance=prov)
    every = max(1, steps // 50)        # 2 % of S
    patience = max(1, int(0.15 * steps))
    box = a.box_h * 3600 * 1.1
    t0, last_ck = time.time() - state["wall"], time.time()
    rng = random.Random(a.seed * 1000 + state["epoch"])
    done = False
    while not done:
        for batch in batches(train, a.batch, rng):
            if state["step"] >= steps:
                done = True
                break
            b, y, m = collate(batch)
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
            state["step"] += 1
            st = state["step"]
            if st % every == 0 or st == steps:
                v = evaluate(model, val, dev, a.batch, a.bf16)
                better = v < state["best"]
                if better:
                    state["best"], state["best_step"] = v, st
                    torch.save({"model": model.state_dict(), "step": st, "val_nll": v, "preset": a.preset, "provenance": prov},
                               out / "best.pt")
                emit(event="eval", step=st, samples=st * a.batch, val_nll_per_token=round(v, 5), best=better,
                     train_total=round(float(o["total"]), 5), lr=sched.get_last_lr()[0],
                     wall_s=round(time.time() - t0, 1))
                if st - state["best_step"] >= patience:
                    emit(event="early_stop", step=st, best_step=state["best_step"])
                    done = True
                    break
            if time.time() - last_ck > a.ck_every_s:
                state["wall"] = time.time() - t0
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "state": state}, ck)
                last_ck = time.time()
                canary.collect(wait=False)
                canary.start(f"step{st}")
            if time.time() - t0 > box:
                emit(event="box_overrun", step=st)
                done = True
                break
        state["epoch"] += 1
        rng = random.Random(a.seed * 1000 + state["epoch"])
    state["wall"] = time.time() - t0
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "state": state}, ck)
    canary.collect(wait=True)
    canary.blocking("end")
    emit(event="end", **state)


if __name__ == "__main__":
    main()
