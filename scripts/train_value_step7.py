"""Step-7 value stage (advisor review Q3): train the LeafHead (+ its query token) on the FROZEN policy trunk.

  python scripts/train_value_step7.py --policy RUN/best.pt --store out/step7/pre --value-store out/step7/value
        --samples S --out RUN/value [--device cuda] [--batch 256] [--lr 3e-4] --canaries C --canaries-sha SHA

Children: every stored sibling (value_data.unpack: one-token perturbations labelled by the judge shape term, kernel
error = 0) plus the expert child (label 1.0) at every labelled position. Loss = MSE. Only leaf.* and value_q train;
the trunk and every encoder are frozen and the memory is detached (BrainV1.value), so this stage cannot change the
policy that STOP D measures (checked: the policy weights are compared at the end). Selection: lowest val-A MSE, eval
every 2 % of S, early stop at 15 % of S, cosine + warmup, AdamW (no decay on the query token, norms, biases).
Reported on val-A at the best checkpoint (D53 calibration, no bar): MSE, MAE, 10-bin reliability, within-sibling
Spearman, top-1 sibling accuracy per position class. Canaries (R5) as train_step7 (launch, background per 30 min,
end). Only train and val_a are read.
"""
import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from polyzero.config import load_config  # noqa: E402
from polyzero.data.store import Store  # noqa: E402
from polyzero.model import value_data as VD  # noqa: E402
from polyzero.model.brain_v1 import load_weights, make  # noqa: E402
from polyzero.model.precompute import unpack  # noqa: E402
from polyzero.model.provenance import provenance, require_clean  # noqa: E402
from polyzero.model.samples import collate  # noqa: E402
from train_step7 import Canaries, to  # noqa: E402


def load(store, vstore, split, limit=0):
    """[(program id, children)] of one split; children = stored siblings + expert children (class from the rows)."""
    pol = {r["id"]: r for r in store.records("program") if r["split"] == split}
    out = []
    for r in vstore.records("value"):
        if r["split"] != split or r["id"] not in pol:
            continue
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
        if limit and len(out) >= limit:
            break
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


def predict(model, kids, dev, batch):
    out = []
    for i in range(0, len(kids), batch):
        b, child, _ = batch_inputs(model, kids[i:i + batch], dev)
        with torch.no_grad():
            _, _, h, pad = model(b)
            out.append(model.value(h, pad, child).float().cpu())
    return torch.cat(out).numpy()


def _spearman(a, b):
    if len(a) < 2:
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def report(kids, pred):
    y = np.array([k["label"] for k in kids])
    rep = {"n": len(kids), "mse": float(((pred - y) ** 2).mean()), "mae": float(np.abs(pred - y).mean())}
    bins = np.clip((np.clip(pred, 0, 1) * 10).astype(int), 0, 9)
    rep["reliability"] = [{"bin": j, "n": int((bins == j).sum()),
                           "pred": round(float(pred[bins == j].mean()), 4) if (bins == j).any() else None,
                           "label": round(float(y[bins == j].mean()), 4) if (bins == j).any() else None}
                          for j in range(10)]
    groups = defaultdict(list)
    for j, k in enumerate(kids):
        groups[(k["pid"], k["t"])].append(j)
    rhos, top = [], defaultdict(lambda: [0, 0])
    for (pid, t), js in groups.items():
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


def main():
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
    a = ap.parse_args()
    if a.no_canaries and a.val_split != "train":
        raise SystemExit("--no-canaries is for smoke runs only (--val-split train)")
    if not a.no_canaries and not (a.canaries and a.canaries_sha):
        raise SystemExit("R5: give --canaries and --canaries-sha")
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    log = (out / "log.jsonl").open("a")

    def emit(**row):
        row["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)

    if a.val_split == "val_a":
        require_clean()  # a real run (R11)
    prov = dict(provenance(policy=a.policy, value_meta=Path(a.value_store) / "value_meta.json",
                           store_meta=Path(a.store) / "precompute_meta.json", canaries=a.canaries),
                seed=a.seed, device=a.device, dtype="fp32")
    canary = Canaries(a, out, emit)
    canary.blocking("launch")
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    cfg = load_config()
    z = torch.load(a.policy, map_location="cpu", weights_only=False)
    model = make(z["preset"], cfg)
    load_weights(model, z["model"])
    model.to(dev).eval()  # eval(): no dropout anywhere; the trunk is frozen
    train_names = [n for n, _ in model.named_parameters() if n.startswith("leaf.") or n == "value_q"]
    frozen = {n: p.detach().clone() for n, p in model.named_parameters() if n not in train_names}
    for n, p in model.named_parameters():
        p.requires_grad_(n in train_names)
    decay = [p for n, p in model.named_parameters() if n in train_names and p.ndim >= 2 and "norm" not in n]
    no = [p for n, p in model.named_parameters() if n in train_names and (p.ndim < 2 or "norm" in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    store, vstore = Store(a.store), Store(a.value_store)
    train = [dict(k, pid=pid) for pid, ks in load(store, vstore, "train", a.train_limit) for k in ks]
    val = [dict(k, pid=pid) for pid, ks in load(store, vstore, a.val_split, a.val_limit) for k in ks]
    steps = a.samples // a.batch
    warm = max(1, int(a.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    emit(event="start", policy=a.policy, policy_step=z.get("step"), preset=z["preset"], samples=a.samples,
         batch=a.batch, lr=a.lr, train_children=len(train), val_children=len(val), argv=sys.argv,
         value_meta=json.loads((Path(a.value_store) / "value_meta.json").read_text()), provenance=prov)
    every, patience = max(1, steps // 50), max(1, int(0.15 * steps))
    best, best_step, st, t0, last_ck = math.inf, 0, 0, time.time(), time.time()
    rng = random.Random(a.seed)
    done = False
    while not done:
        order = list(range(len(train)))
        rng.shuffle(order)
        for i in range(0, len(order) - a.batch + 1 if len(order) >= a.batch else 1, a.batch):
            if st >= steps:
                done = True
                break
            kids = [train[j] for j in order[i:i + a.batch]]
            b, child, y = batch_inputs(model, kids, dev)
            with torch.no_grad():
                _, _, h, pad = model(b)
            v = model.value(h, pad, child)
            loss = ((v - y) ** 2).mean()
            if not torch.isfinite(loss):
                emit(event="nan", step=st)
                raise SystemExit(3)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            st += 1
            if st % every == 0 or st == steps:
                mse = float(((predict(model, val, dev, a.batch) - np.array([k["label"] for k in val])) ** 2).mean())
                better = mse < best
                if better:
                    best, best_step = mse, st
                    torch.save({"model": model.state_dict(), "step": st, "val_mse": mse, "preset": z["preset"],
                                "policy": a.policy, "provenance": prov}, out / "best.pt")
                emit(event="eval", step=st, val_mse=round(mse, 6), best=better, train_mse=round(float(loss), 6),
                     lr=sched.get_last_lr()[0], wall_s=round(time.time() - t0, 1))
                if st - best_step >= patience:
                    emit(event="early_stop", step=st, best_step=best_step)
                    done = True
                    break
            if time.time() - last_ck > a.ck_every_s:
                last_ck = time.time()
                canary.collect(wait=False)
                canary.start(f"step{st}")
    drift = [n for n, p in model.named_parameters() if n in frozen and not torch.equal(p.detach(), frozen[n])]
    if drift:
        emit(event="policy_changed", params=drift[:5])
        raise SystemExit(5)
    zb = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(zb["model"])
    model.to(dev)
    rep = report(val, predict(model, val, dev, a.batch))
    (out / "report_val.json").write_text(json.dumps(rep, indent=1))
    canary.collect(wait=True)
    canary.blocking("end")
    emit(event="end", step=st, best=best, best_step=best_step, mse=rep["mse"], mae=rep["mae"],
         spearman=rep["within_sibling_spearman"], top1=rep["top1_by_class"])


if __name__ == "__main__":
    main()
