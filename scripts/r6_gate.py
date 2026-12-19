"""Step-7 checkpoint regression gate (D53 R6), using fp32 on CPU."""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.data.store import Store  # noqa: E402
from polyzero.model.brain_v1 import load_weights, make  # noqa: E402
from polyzero.model.provenance import provenance  # noqa: E402
from scripts.eval_step7 import decode_score, val_a512  # noqa: E402
from scripts.train_step7 import evaluate, load  # noqa: E402


def verdict(inc: dict, cand: dict) -> tuple[bool, list[str]]:
    reasons = []
    for key in ("nll", "iou_seven", "iou_a512"):
        before, after = inc[key], cand[key]
        if before is None and after is None:
            continue
        if before is None or after is None:
            reasons.append(f"{key} is missing for one checkpoint")
        elif key == "nll":
            if after > before * 1.01:
                reasons.append(f"nll increased by more than 1% ({before} to {after})")
        elif after < before - 0.005:
            reasons.append(f"{key} decreased by more than 0.005 ({before} to {after})")
    return not reasons, reasons


def measure(path, cfg, val, seven, a512):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = make(checkpoint["preset"], cfg)
    load_weights(model, checkpoint["model"])
    nll = evaluate(model, val, torch.device("cpu"), batch=256, bf16=False, exclude_role_from_nll=True)
    model.eval()  # evaluate restores training mode
    return {
        "nll": nll,
        "iou_seven": mean(decode_score(model, name, prog, cfg)["iou"] for name, prog in seven),
        "iou_a512": (None if a512 is None else
                     mean(decode_score(model, name, prog, cfg)["iou"] for name, prog in a512)),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--incumbent", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--store", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--val-split", default="val_a", choices=("val_a", "train"), help="train is for smoke tests")
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--a512-limit", type=int, default=512)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--skip-a512", action="store_true")
    a = ap.parse_args(argv)
    if torch.cuda.is_available():
        raise SystemExit("refusing: hide the GPU (R6 evaluation runs fp32 on CPU)")
    torch.set_num_threads(a.threads)

    cfg = load_config()
    programs, _ = load(Store(a.store), a.val_split, a.val_limit)
    val = [sample for program in programs for sample in program]
    if not val:
        raise SystemExit(f"no validation samples in split {a.val_split}")
    seven = [(p.stem, ir.load(p)) for p in sorted((ROOT / "examples").glob("[0-9a-z]*.yaml"))]
    if len(seven) != 7:
        raise SystemExit(f"expected 7 example programs, found {len(seven)}")
    a512 = None if a.skip_a512 else val_a512(a.store, cfg, a.a512_limit)
    if a512 == []:
        raise SystemExit("no programs selected for val_a512")

    inc = measure(a.incumbent, cfg, val, seven, a512)
    cand = measure(a.candidate, cfg, val, seven, a512)
    ok, reasons = verdict(inc, cand)
    summary = {"incumbent": inc, "candidate": cand, "verdict": "PASS" if ok else "FAIL", "reasons": reasons}
    prov = provenance(incumbent=a.incumbent, candidate=a.candidate, store_meta=a.store / "precompute_meta.json")
    settings = {"val_split": a.val_split, "val_limit": a.val_limit,
                "a512_limit": None if a.skip_a512 else a.a512_limit, "threads": a.threads}
    report = json.dumps(dict(summary, provenance=prov, settings=settings), indent=2, allow_nan=False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(report + "\n")
    print(json.dumps(summary))
    return 0 if ok else 6


if __name__ == "__main__":
    raise SystemExit(main())
