"""Step-7 evaluation (advisor review changes 12 and 14): greedy decode (policy + residuals + masks; no refine, no value)
of a BrainV1 checkpoint, fp32 on CPU with the GPU hidden (Q5 (v)).

  python scripts/eval_step7.py --ckpt RUN/best.pt --set seven|val_a512 [--store out/step7/pre] --out FILE.jsonl

Fast IoU = judge v1 mean orbit IoU (`iou_orbit`, the judge's render settings) of the decoded program vs the target,
numpy reference kernel, gates "fast"; any failure (decode, kernel, a fast gate) = 0, counted. Sets (R6 regression
sets): `seven` = examples/ (the 7); `val_a512` = a fixed, stratified 512-program val-A subset (round-robin over
kind x budget cells, each cell in sha256(id) order). Zero reasons are counted (R13): a decode / IR error is a
legality gap (e.g. a linear array offset whose residuals round all 3 axes to 0: not maskable by class, since no bin
centre is exactly 0), a gate name is the judge's. The test split, val-B, held-out kinds, H1/H2 and the 45 are not
accepted here (STOP D gets its own pre-registered script).
"""
import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.judge.soft import Target, score  # noqa: E402
from polyzero.kernel import build  # noqa: E402
from polyzero.model.brain_v1 import load_weights, make  # noqa: E402
from polyzero.model.decode_v1 import TargetInfo, greedy  # noqa: E402
from polyzero.model.provenance import provenance  # noqa: E402


def val_a512(store_root, cfg, n=512):
    from polyzero.data.store import Store
    from polyzero.gen import generate
    from polyzero.kernel import width_nf
    cells = defaultdict(list)
    for r in Store(store_root).records("program"):
        if r["split"] == "val_a":
            cells[(r["cell"][0], r["cell"][1])].append(r["id"])
    for k in cells:
        cells[k].sort(key=lambda i: hashlib.sha256(i.encode()).hexdigest())
    order, j = [], 0
    while len(order) < n and any(j < len(v) for v in cells.values()):
        order += [v[j] for _, v in sorted(cells.items()) if j < len(v)]
        j += 1
    out = []
    for rid in order[:n]:
        k, b, p, s = rid.split("/")
        nf, _, _ = width_nf.normalise(generate(k, b, p, int(s), cfg), cfg, check=False)
        out.append((rid, nf))
    return out


def decode_score(model, name, prog, cfg):
    """One greedy decode + Fast IoU row: iou (failure = 0), raw_iou, gate codes, error, tokens, parts, seconds."""
    t0 = time.time()
    with torch.no_grad():
        got, toks, why = greedy(model, TargetInfo.of(prog, cfg), cfg)
    iou, raw, gate = 0.0, None, []
    if got is not None:
        try:
            target = Target(build(prog, cfg), prog, cfg)
            s = score(build(got, cfg), got, target, cfg, gates="fast")
            raw, gate = float(s["iou_orbit"]), [x.code for x in s["failures"]]
            iou = 0.0 if gate else raw
        except Exception as e:  # noqa: BLE001 - counted
            why = f"build:{type(e).__name__}"
    return {"name": name, "iou": round(iou, 5), "raw_iou": raw, "gate": gate, "error": why, "tokens": len(toks),
            "parts": None if got is None else len(got.parts), "seconds": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--set", required=True, choices=["seven", "val_a512"])
    ap.add_argument("--store", default="out/step7/pre")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if torch.cuda.is_available():
        raise SystemExit("refusing: hide the GPU (evaluation runs fp32 on CPU)")
    torch.set_num_threads(a.threads)
    cfg = load_config()
    z = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = make(z["preset"], cfg)
    load_weights(model, z["model"])
    model.eval()
    progs = ([(p.stem, ir.load(p)) for p in sorted((ROOT / "examples").glob("[0-9a-z]*.yaml"))]
             if a.set == "seven" else val_a512(a.store, cfg))
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    prov = provenance(ckpt=a.ckpt)
    ious, fails, reasons = [], 0, defaultdict(int)
    with out.open("w") as f:
        for name, prog in progs:
            row = dict(decode_score(model, name, prog, cfg), ckpt=a.ckpt, ckpt_step=z.get("step"), set=a.set,
                       git=prov["git"], clean=prov["clean"], ckpt_sha256=prov["ckpt_sha256"])
            iou, why, gate = row["iou"], row["error"], row["gate"]
            ious.append(iou)
            if iou == 0.0:
                fails += 1
                reasons[why or ",".join(sorted(set(gate))) or "zero_iou"] += 1
            f.write(json.dumps(row) + "\n")
            f.flush()
    print(json.dumps({"set": a.set, "n": len(ious), "mean_fast_iou": round(sum(ious) / max(len(ious), 1), 5),
                      "zero": fails, "zero_reasons": dict(sorted(reasons.items()))}))


if __name__ == "__main__":
    main()
