"""M2 step 7 actions_v1 codec bake-off (advisor 15 Dec, docs/m2/step7_advisor_review.md Q1, evidence (a), (c), (d)).

Seen sets only (D45 R7): the 45 (targets/m1v2), the 7 (examples), pilot / merged generator kinds (seeds 0..N-1 per
cell). Never targets/h1|h2 (refused).

Variants (codec options of polyzero.model.actions, `c`):
  W = world POSE, P = POSE in the parent frame; translate 2048 = coarse 64 x fine 32; size 128 or 256 log bins.
Measures per program and variant:
  exact   residuals kept: faces equal, seams equal, max |dv| (m), full gates equal to the source's   (evidence a)
  bins    residuals dropped: judge v1 mean orbit IoU at judge.res on the SOURCE's rig; full-gate pass; contact pass
  jitter  fixed seed per program: +-1 bin on every binned field (translate: +-1 fine), 1 coarse bin (+-32) on 5 % of
          translate axes, +-1 class on 5 % of rotate axes; then decoded without residuals                   (evidence d)
  size    residuals dropped for `size` only (the F7 size rule: 128 iff pooled mean IoU >= .99)
Pre-registered choice (advisor Q1, DECISIONS row before the run): P iff jitter full-gate pass(P) >= W, jitter mean
IoU(P) >= W - .01 and bins-only mean IoU(P) >= W - .005; else W.
"""
import argparse
import copy
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TB = 2048
VARIANTS = {
    "W256": {"pose_frame": "world", "translate_bins": TB, "size_bins": 256},
    "P256": {"pose_frame": "parent", "translate_bins": TB, "size_bins": 256},
    "W128": {"pose_frame": "world", "translate_bins": TB, "size_bins": 128},
    "P128": {"pose_frame": "parent", "translate_bins": TB, "size_bins": 128},
}
CONTACT = ("floating_part",)  # the contact failure code of judge.checks (reported apart from the other gates)
_CFG = None


def _init():
    global _CFG
    from polyzero.config import load_config
    _CFG = load_config()


def sources(kinds, seeds):
    """[(name, loader)] of the seen programs: the 45, the 7, then kind/budget/preset/seed of the generator kinds."""
    out = [(f"m1v2/{p.stem}", ("file", str(p))) for p in sorted((ROOT / "targets/m1v2").glob("[0-9]*.yaml"))]
    out += [(f"examples/{p.stem}", ("file", str(p))) for p in sorted((ROOT / "examples").glob("[0-9a-z]*.yaml"))]
    if kinds:
        from polyzero.gen import PRESETS, registry
        reg = registry()
        for k in kinds:
            for b in reg[k].BUDGETS:
                for p in PRESETS:
                    out += [(f"{k}/{b}/{p}/{s}", ("gen", k, b, p, s)) for s in range(seeds)]
    for _, src in out:
        if src[0] == "file" and ("targets/h1" in src[1] or "targets/h2" in src[1]):
            raise SystemExit("refuse: held-out path")  # R7
    return out


def _load(src, cfg):
    from polyzero import ir
    if src[0] == "file":
        return ir.load(src[1])
    from polyzero.gen import generate
    from polyzero.gen.grammar import config
    return generate(src[1], src[2], src[3], src[4], config())


def jitter(tokens, seed, c):
    """The fixed-seed perturbation of evidence (d) on a token list (bins only; residuals are dropped at decode)."""
    rng = np.random.default_rng(seed)
    t = copy.deepcopy(tokens)
    nt, nrot = c["translate_bins"], round(360 / 7.5)

    def bump(kr, n, d):
        k, r = kr
        return [int(min(n - 1, max(0, k + d))), r]

    for tok in t[1:-1]:
        for key in ("translate", "offset"):
            if key in tok and isinstance(tok[key], list):
                tok[key] = [bump(kr, nt, int(rng.choice([-1, 1])) + (int(rng.choice([-32, 32])) if rng.random() < .05
                                                                        else 0)) for kr in tok[key]]
        if "rotate" in tok:
            tok["rotate"] = [[(kr[0] + int(rng.choice([-1, 1]))) % nrot, kr[1]] if rng.random() < .05 else kr
                             for kr in tok["rotate"]]
        if "size" in tok and tok["t"] == "PRIM":
            tok["size"] = [bump(kr, c["size_bins"], int(rng.choice([-1, 1]))) for kr in tok["size"]]
        for key in ("width", "distance", "inset"):
            if isinstance(tok.get(key), dict):
                tok[key]["bin"] = bump(tok[key]["bin"], 32, int(rng.choice([-1, 1])))
        for key in ("factor", "position"):
            if key in tok:
                tok[key] = bump(tok[key], 32, int(rng.choice([-1, 1])))
    return t


def _meshes(parts):
    return {p.name: p.mesh for p in parts}


def _exact(src_prog, src_parts, dec, cfg):
    """faces/seams equal and max |dv| between the source's built parts and the decoded program's (decoded part p{i}
    = part_order[i]; mirror copies carry the '.mirror_*' suffix)."""
    from polyzero.ir.validator import analyse
    from polyzero.kernel import build
    from polyzero.model.normal_form import part_order
    _, an = analyse(src_prog, cfg)
    order = part_order(an, cfg)
    a = _meshes(build(an, cfg))
    b = _meshes(build(dec, cfg))
    if len(a) != len(b):
        return False, float("inf")
    dv, same = 0.0, True
    for name, mb in b.items():
        base, _, suf = name.partition(".")
        ma = a.get(order[int(base[1:])] + (("." + suf) if suf else ""))
        if ma is None or ma.verts.shape != mb.verts.shape or not np.array_equal(np.asarray(ma.faces, dtype=object),
                                                                                  np.asarray(mb.faces, dtype=object)):
            return False, float("inf")
        same &= sorted(map(tuple, ma.seams)) == sorted(map(tuple, mb.seams)) if hasattr(ma, "seams") else True
        dv = max(dv, float(np.abs(ma.verts - mb.verts).max()) if len(ma.verts) else 0.0)
    return bool(same), dv


def evaluate(job):
    name, src, variants, modes = job
    from polyzero.bench.m1_targets import silhouettes
    from polyzero.judge.checks import check
    from polyzero.judge.soft import mean_iou
    from polyzero.kernel import build
    from polyzero.model import actions as A
    from polyzero.render import camera_rig, frame, triangle_soup
    cfg = _CFG
    row = {"name": name}
    try:
        prog = _load(src, cfg)
        parts = build(prog, cfg)
        ref_codes = sorted({f.code for f in check(parts, prog, cfg)})
    except Exception as e:  # noqa: BLE001
        row["error"] = f"source:{type(e).__name__}"
        return row
    row["source_gates"] = ref_codes
    soup = triangle_soup(parts)
    views = camera_rig(cfg, *frame(soup["verts"].reshape(-1, 3)))
    res = cfg["judge"]["res"]
    sa = silhouettes(soup, views, res, cfg)
    seed = sum(map(ord, name)) * 7919 % 2**31

    def score(dec):
        try:
            dp = build(dec, cfg)
            codes = sorted({f.code for f in check(dp, dec, cfg)})
            sb = silhouettes(triangle_soup(dp), views, res, cfg)
            return {"iou": round(mean_iou(sa, sb, cfg["render"]["orbit_views"]), 6), "gates": not codes,
                    "contact": not any(c in CONTACT for c in codes), "codes": codes}
        except Exception as e:  # noqa: BLE001 - a decode that does not build counts as a failure, IoU 0
            return {"iou": 0.0, "gates": False, "contact": False, "codes": [f"error:{type(e).__name__}"]}

    for v in variants:
        c = variants[v]
        try:
            tok = A.encode(prog, cfg, c)
        except Exception as e:  # noqa: BLE001
            row[v] = {"error": f"encode:{type(e).__name__}"}
            continue
        out = {}
        if "exact" in modes:
            dec = A.decode(tok, cfg, residuals=True, c=c)
            same, dv = _exact(prog, parts, dec, cfg)
            codes = sorted({f.code for f in check(build(dec, cfg), dec, cfg)})
            out["exact"] = {"faces_seams": same, "dv": dv, "gates_equal": codes == ref_codes}
        if "bins" in modes:
            out["bins"] = score(A.decode(tok, cfg, residuals=False, c=c))
        if "jitter" in modes:
            out["jitter"] = score(A.decode(jitter(tok, seed, c), cfg, residuals=False, c=c))
        if "size" in modes:
            out["size"] = score(A.decode(tok, cfg, residuals=["size"], c=c))
        row[v] = out
    return row


def summary(rows, variants, modes):
    s = {}
    for v in variants:
        for m in modes:
            r = [x[v][m] for x in rows if v in x and m in x.get(v, {})]
            if not r:
                continue
            if m == "exact":
                s[f"{v}/exact"] = {"n": len(r), "pass": sum(x["faces_seams"] and x["dv"] <= 1e-4 and x["gates_equal"]
                                                            for x in r), "max_dv": max(x["dv"] for x in r)}
            else:
                iou = np.array([x["iou"] for x in r])
                s[f"{v}/{m}"] = {"n": len(r), "mean_iou": round(float(iou.mean()), 5),
                                 "p5_iou": round(float(np.percentile(iou, 5)), 5), "min_iou": round(float(iou.min()), 5),
                                 "gates": round(sum(x["gates"] for x in r) / len(r), 5),
                                 "contact": round(sum(x["contact"] for x in r) / len(r), 5)}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="", help="comma-separated generator kinds (seen); empty = the 45 + 7 only")
    ap.add_argument("--seeds", type=int, default=10, help="seeds per kind x budget x preset cell")
    ap.add_argument("--variants", default="W256,P256")
    ap.add_argument("--modes", default="exact,bins,jitter")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--size-lo", type=float, required=True,
                    help="size range floor x D: D54 rule, from codec_field_stats.py size_lo_rule on the same pool")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("PYTHONHASHSEED=0 required")
    if a.workers > 14:
        sys.exit("at most 14 workers")
    variants = {v: {**VARIANTS[v], "size_range": [a.size_lo, 1.0]} for v in a.variants.split(",")}
    modes = a.modes.split(",")
    jobs = [(n, s, variants, modes) for n, s in sources([k for k in a.kinds.split(",") if k], a.seeds)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0, rows = time.time(), []
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool, open(out / "rows.jsonl", "w") as fh:
        for i, r in enumerate(pool.imap(evaluate, jobs, chunksize=2)):
            rows.append(r)
            fh.write(json.dumps(r, sort_keys=True) + "\n")
            fh.flush()
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    s = {"n": len(rows), "errors": [r for r in rows if "error" in r], "wall_s": round(time.time() - t0),
         "variants": variants, "summary": summary(rows, variants, modes)}
    (out / "summary.json").write_text(json.dumps(s, indent=1, sort_keys=True))
    print(json.dumps(s["summary"], indent=1))


if __name__ == "__main__":
    main()
