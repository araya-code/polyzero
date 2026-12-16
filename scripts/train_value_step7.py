"""Step-7 value stage (advisor review Q3): train the LeafHead (+ its query token) on the FROZEN policy trunk.

  python scripts/train_value_step7.py --policy RUN/best.pt --store out/step7/pre --value-store out/step7/value
        --samples S --out RUN/value [--device cuda] [--batch 256] [--lr 3e-4] --canaries C --canaries-sha SHA

Children: every stored sibling (value_data.unpack: one-token perturbations labelled by the judge shape term, kernel
error = 0) plus the expert child (label 1.0) at every labelled position. Loss = MSE. Only leaf.* and value_q train;
the trunk and every encoder are frozen and the memory is detached (BrainV1.value), so this stage cannot change the
policy that STOP D measures (checked: the policy weights are compared at the end). Selection: lowest val-A MSE, eval
every 2 % of S, early stop at 15 % of S, cosine + warmup, AdamW (no decay on the query token, norms, biases).
Reported on val-A at the best checkpoint (D53 calibration, no bar): MSE, MAE, 10-bin reliability, within-sibling
Spearman, top-1 sibling accuracy per position class. Canaries (R5) run as in train_step7. Only train and val_a are read.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from polyzero.config import load_config  # noqa: E402
from polyzero.model import value_data as VD  # noqa: E402
from polyzero.model.brain_v1 import load_weights, make  # noqa: E402
from polyzero.model.ckpt import (Checkpoints, SampleStream, add_input_args, checked_store, program_subset,
                               resume_identity, seed_rng, split_records, train_summary, validate_inputs)  # noqa: E402
from polyzero.model.inputs import refuse_held_out, sha256  # noqa: E402
from polyzero.model.precompute import unpack  # noqa: E402
from polyzero.model.provenance import provenance, require_clean  # noqa: E402
from polyzero.model.samples import collate  # noqa: E402
from scripts.train_step7 import Canaries, to  # noqa: E402


def load(store, vstore, split, limit=0):
    """[(program id, children)] of one split; children = stored siblings + expert children (class from the rows)."""
    pol = {r["id"]: r for r in split_records(store, "program", split)}
    out = []
    records = [r for r in split_records(vstore, "value", split) if r["id"] in pol]
    for r in program_subset(records, limit):
        p = pol[r["id"]]
        parents = unpack(p["step7"], store.arrays(p))
        kids = VD.unpack(r["step7v"], vstore.arrays(r), parents)
        cls = {}
        for k in kids:
            cls[k["t"]] = k["class"]
        for t in sorted(cls):
            e = VD.expert_child(parents, t)
            e["class"] = cls[t]
            kids.append(e)
        out.append((r["id"], kids))
    return out


def batch_inputs(model, kids, dev):
    b, _, _ = collate([k["parent"] for k in kids])
    b = to(b, dev)
    with torch.no_grad():
        child_state = torch.stack([model.open_state_of(k["open_rows"]) for k in kids])
    child = {"open_feat": torch.as_tensor(np.stack([k["open"] for k in kids]), dtype=torch.float32, device=dev),
             "open_state": child_state.to(dev),
             "state": torch.as_tensor(np.stack([k["state"] for k in kids]), device=dev),
             "target": b["target"], "palette": b["palette"]}
    y = torch.tensor([k["label"] for k in kids], dtype=torch.float32, device=dev)
    return b, child, y


@torch.no_grad()
def predict(model, kids, dev, batch):
    if not kids:
        raise ValueError("validation split has no children")
    out = []
    with torch.autocast(dev.type, enabled=False):
        for i in range(0, len(kids), batch):
            b, child, _ = batch_inputs(model, kids[i:i + batch], dev)
            _, _, h, pad = model(b)
            out.append(model.value(h, pad, child).float().cpu())
    pred = torch.cat(out).numpy()
    if not np.isfinite(pred).all():
        raise ValueError("non-finite validation prediction")
    return pred


def _average_ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts + 1) / 2)[inverse]


def _spearman(a, b):
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(_average_ranks(a), _average_ranks(b))[0, 1])


def sibling_groups(kids):
    groups = defaultdict(list)
    for j, k in enumerate(kids):
        groups[(k["pid"], k["t"])].append(j)
    return list(groups.values())


def value_selection(pred, y, groups):
    mse = float(((pred - y) ** 2).mean())
    if not math.isfinite(mse):
        raise ValueError("non-finite validation MSE")
    selectable = any(len(js) >= 2 and np.ptp(pred[js]) > 0 and np.ptp(y[js]) > 0 for js in groups)
    return mse, selectable


def value_param_groups(model, wd):
    decay, no = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            group = no if name == "value_q" or p.ndim < 2 or "norm" in name else decay
            group.append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no, "weight_decay": 0.0}]


def report(kids, pred):
    y = np.array([k["label"] for k in kids])
    rep = {"n": len(kids), "mse": float(((pred - y) ** 2).mean()), "mae": float(np.abs(pred - y).mean())}
    bins = np.clip((np.clip(pred, 0, 1) * 10).astype(int), 0, 9)
    rep["reliability"] = [{"bin": j, "n": int((bins == j).sum()),
                           "pred": round(float(pred[bins == j].mean()), 4) if (bins == j).any() else None,
                           "label": round(float(y[bins == j].mean()), 4) if (bins == j).any() else None}
                          for j in range(10)]
    rhos, top = [], defaultdict(lambda: [0, 0])
    for js in sibling_groups(kids):
        if len(js) < 2:
            continue
        r = _spearman(pred[js], y[js])
        if r is not None:
            rhos.append(r)
        cls = kids[js[0]]["class"]
        best_y = y[js].max()
        top[cls][0] += int(y[js][int(np.argmax(pred[js]))] >= best_y)
        top[cls][1] += 1
    rep["within_sibling_spearman"] = round(float(np.mean(rhos)), 4) if rhos else None
    rep["sibling_groups"] = len(rhos)
    rep["top1_by_class"] = {c: {"acc": round(a / n, 4), "groups": n} for c, (a, n) in sorted(top.items())}
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--value-store", required=True)
    ap.add_argument("--samples", type=int, required=True, help="S: children seen in total")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--box-h", type=float, default=6.0)
    ap.add_argument("--warmup", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--val-split", default="val_a", choices=["val_a", "train"], help="train: smoke tests only")
    ap.add_argument("--canaries")
    ap.add_argument("--canaries-sha")
    ap.add_argument("--canaries-smoke-good-only", action="store_true")
    ap.add_argument("--canary-workers", type=int, default=4)
    ap.add_argument("--ck-every-s", type=float, default=1800.0)
    ap.add_argument("--no-canaries", action="store_true", help="smoke only: needs --val-split train")
    ap.add_argument("--fixed-steps", action="store_true", help="run the full budget for a rate probe")
    ap.add_argument("--select-mse-only", action="store_true", help="select on MSE even when rank metrics are undefined")
    ap.add_argument("--resume", action="store_true")
    add_input_args(ap)
    a = ap.parse_args(argv)
    refuse_held_out(a.store, a.value_store, a.policy, a.out, a.canaries, a.manifest, a.programs)
    policy_sha = sha256(a.policy)
    out = Path(a.out)
    with Checkpoints(out, a.resume, "value", policy_sha256=policy_sha) as ckpt, \
            (out / "log.jsonl").open("a") as log, ExitStack() as stack:
        train_run(a, ckpt, log, stack)


def train_run(a, ckpt, log, stack):
    def emit(**row):
        row["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        log.write(json.dumps(row, allow_nan=False) + "\n")
        log.flush()
        print(json.dumps(row, allow_nan=False), flush=True)

    store = checked_store(a.store, "precompute_meta.json")
    vstore = checked_store(a.value_store, "value_meta.json")
    skipped_val_a = validate_inputs(a, store, vstore)
    real = a.val_split == "val_a"
    if real:
        require_clean()
    value_meta = vstore.root / "value_meta.json"
    prov = dict(provenance(value_meta=value_meta, store_meta=store.root / "precompute_meta.json",
                           canaries=a.canaries), policy_sha256=ckpt.stage["policy_sha256"],
                seed=a.seed, device=a.device, dtype="fp32")
    train_progs = load(store, vstore, "train", a.train_limit)
    train = [dict(k, pid=pid) for pid, ks in train_progs for k in ks]
    val_progs = load(store, vstore, a.val_split, a.val_limit)
    if not val_progs or any(not ks for _, ks in val_progs):
        raise ValueError("validation split has programs without children or is empty")
    val = [dict(k, pid=pid) for pid, ks in val_progs for k in ks]
    val_y = np.array([k["label"] for k in val], dtype=np.float32)
    groups = sibling_groups(val)
    stream = SampleStream(train, a.seed)
    train_info = train_summary([pid for pid, _ in train_progs])
    identity = resume_identity(a, prov, train_info, ROOT, store_index=store.root / "index.jsonl",
                               value_index=vstore.root / "index.jsonl")
    canary = stack.enter_context(Canaries(a, ckpt.path, emit))
    canary.blocking("resume" if a.resume else "launch")
    seed_rng(a.seed)
    dev = torch.device(a.device)
    with open(a.policy, "rb") as f:
        z = torch.load(f, map_location="cpu", weights_only=False)
        f.seek(0)
        if hashlib.file_digest(f, "sha256").hexdigest() != ckpt.stage["policy_sha256"]:
            raise ValueError("policy checkpoint changed during launch")
    if z.get("stage", "policy") != "policy" or (real and z.get("usable") is not True):
        raise ValueError("value stage requires a policy checkpoint usable for this run")
    model = make(z["preset"], load_config())
    load_weights(model, z["model"])
    model.to(dev).eval()  # no dropout anywhere; the trunk is frozen
    frozen = {}
    for name, p in model.named_parameters():
        trainable = name.startswith("leaf.") or name == "value_q"
        p.requires_grad_(trainable)
        if not trainable:
            frozen[name] = p.detach().clone()
    opt = torch.optim.AdamW(value_param_groups(model, a.wd), lr=a.lr, betas=(0.9, 0.95))
    steps = a.samples // a.batch
    warm = max(1, int(a.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    state = ckpt.restore(identity, model, opt, sched, stream)
    if state is None:
        state = {"step": 0, "best": None, "best_step": 0, "wall": 0.0, "done": False}
        emit(event="start", policy=a.policy, policy_step=z.get("step"), preset=z["preset"], samples=a.samples,
             batch=a.batch, lr=a.lr, train_children=len(train), val_children=len(val), argv=sys.argv,
             val_a_skipped=skipped_val_a, **train_info, value_meta=json.loads(value_meta.read_text()), provenance=prov)
    else:
        emit(event="resume", provenance=prov, samples=state["step"] * a.batch, **state, **stream.state_dict())
    every, patience = max(1, steps // 50), max(1, int(0.15 * steps))
    t0, last_ck = time.monotonic() - state["wall"], time.monotonic()
    state.setdefault("train_s", 0.0)
    while not state["done"]:
        if time.monotonic() - t0 > a.box_h * 3600 * 1.1:
            emit(event="box_overrun", step=state["step"])
            state["done"] = True
            break
        step_start = time.monotonic()
        b, child, y = batch_inputs(model, stream.take(a.batch), dev)
        with torch.no_grad():
            _, _, h, pad = model(b)
        v = model.value(h, pad, child)
        loss = ((v - y) ** 2).mean()
        if not torch.isfinite(loss):
            emit(event="nan", step=state["step"])
            raise SystemExit(3)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        state["step"] += 1
        st = state["step"]
        best = None
        state["done"] = st == steps
        evaluating = st % every == 0 or state["done"]
        if evaluating and dev.type == "cuda":
            torch.cuda.synchronize(dev)
        state["train_s"] += time.monotonic() - step_start
        if evaluating:
            canary.collect()
            mse, selectable = value_selection(predict(model, val, dev, a.batch), val_y, groups)
            better = (selectable or a.select_mse_only) and (state["best"] is None or mse < state["best"])
            if better:
                state["best"], state["best_step"] = mse, st
                best = {"val_mse": mse, "preset": z["preset"], "policy": a.policy, "provenance": prov}
            emit(event="eval", step=st, samples=st * a.batch, val_mse=round(mse, 6), best=better,
                 selectable=selectable, train_s=state["train_s"], train_mse=round(float(loss.detach()), 6),
                 lr=sched.get_last_lr()[0], wall_s=round(time.monotonic() - t0, 1))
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
    drift = [n for n, p in model.named_parameters() if n in frozen and not torch.equal(p.detach(), frozen[n])]
    if drift:
        emit(event="policy_changed", params=drift[:5])
        raise SystemExit(5)
    state["wall"] = time.monotonic() - t0
    canary.blocking("end")
    ckpt.save(identity, model, opt, sched, stream, state, dev, certify=real)
    if ckpt.best_ref is None:
        raise ValueError("no selectable value checkpoint: all validation sibling ranks were undefined")
    zb = torch.load(ckpt.best, map_location="cpu", weights_only=False)
    model.load_state_dict(zb["model"])
    rep = report(val, predict(model, val, dev, a.batch))
    (ckpt.path / "report_val.json").write_text(json.dumps(rep, indent=1, allow_nan=False))
    emit(event="end", samples=state["step"] * a.batch, **state, **stream.state_dict(), mse=rep["mse"], mae=rep["mae"],
         spearman=rep["within_sibling_spearman"], top1=rep["top1_by_class"])


if __name__ == "__main__":
    main()
