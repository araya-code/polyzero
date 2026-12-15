"""R5 canary check (step-7 review item 11): re-evaluate every frozen canary with the dataset's own row function
(build_dataset_v0._evaluate, torch raster = the reference) and require the frozen verdict.

  good canary: ok and the same NF hash;  bad canary: not ok, the same reason and the same raw hash.

The file's sha256 must equal the one given (the dataset meta's canaries_sha256). Any miss, a sha mismatch or an error
is a FAIL; the caller (train_step7, value_labels, STOP D) stops. Canaries test the Judge + kernel + generators + codec
pipeline, so a check covers every checkpoint written since the previous check.

  python scripts/canary_check.py --canaries OUT/canaries.jsonl --sha SHA256 [--workers 4]
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_dataset_v0 as B  # noqa: E402

KEYS = ("ok", "reason", "hash", "raw_hash")


def _job(r):
    return (r["kind"], r["budget"], r["preset"], r["seed"])


def check(path, sha, workers=4, require_both=True):
    """-> dict(ok, n, misses, seconds). Raises nothing: every problem is a miss."""
    t0 = time.time()
    path = Path(path)
    got_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if got_sha != sha:
        return {"ok": False, "n": 0, "misses": [f"sha {got_sha} != {sha}"], "seconds": 0.0}
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    if not rows or (require_both and {r["canary"] for r in rows} != {"good", "bad"}):
        return {"ok": False, "n": len(rows), "misses": ["need good and bad canaries"], "seconds": 0.0}
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=B._init, initargs=("torch",)) as pool:
        now = pool.map(B._evaluate, [_job(r) for r in rows])
    misses = []
    for r, n in zip(rows, now):
        want = {k: r.get(k) for k in KEYS}
        have = {k: n.get(k) for k in KEYS}
        if want != have or n["ok"] != (r["canary"] == "good"):
            misses.append({"job": _job(r), "canary": r["canary"], "want": want, "have": have})
    return {"ok": not misses, "n": len(rows), "misses": misses, "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canaries", required=True)
    ap.add_argument("--sha", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke-good-only", action="store_true", help="smoke data only: no bad canaries (never a pass)")
    a = ap.parse_args()
    r = check(a.canaries, a.sha, a.workers, require_both=not a.smoke_good_only)
    if a.smoke_good_only:
        r["smoke"] = True
    print(json.dumps(r))
    sys.exit(0 if r["ok"] else 2)


if __name__ == "__main__":
    main()
