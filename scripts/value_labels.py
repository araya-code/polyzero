"""Step-7 value labels (advisor review 15 Dec, Q3): one-token perturbations of the expert program, labelled by the
judge v1 shape term (no gates) of the full perturbed program vs the target, numpy reference kernel + judge (R4).

Per program (seen train rows only; never h1/h2), 8 positions drawn with a fixed seed (sha256 of the program name):
  - 2 siblings of the same token type (and op kind / array mode / prim type), drawn by the frozen STOP C empirical
    rule (leaf_sibling_build.Empirical, docs/m2/stop_c/token_field_hist.json, sha-checked) in the STOP C codec's
    token space; the sibling replaces the expert token, the expert suffix is kept;
  - structural siblings where the grammar allows them: early POSE (the open part closes with its own expert POSE,
    its remaining body tokens dropped) and early END (the program stops here).
Each perturbed program is decoded, then re-encoded and decoded with the step-7 field-table codec: the label is on what
is built (R13), and the stored child token is the table-codec token at that position. A decode / kernel error is
label 0 (counted). The expert child is 1.0 by construction (not stored).
Rows: {name, t, class (same_op|next_op|new_part|pose|end, by the expert token at t), sibling, kind, label, error}.
"""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

HIST = "docs/m2/stop_c/token_field_hist.json"
HIST_SHA = "d3e64fd39dd05b89425c96bd24acc786462a65c8304689d5b022def9e44deb29"
POSITIONS, SIBLINGS = 8, 2


def classify(tokens, t):
    typ = tokens[t]["t"]
    if typ == "END":
        return "end"
    if typ == "POSE":
        return "pose"
    if typ == "PART":
        return "new_part"
    prev = tokens[t - 1]["t"]
    return "next_op" if prev in ("PRIM", "PRE", "OP", "ARRAY", "MIRROR_OP") else "same_op"


def _sub(tok):
    return tok.get("kind") or tok.get("mode") or tok.get("type")


def siblings(tokens, t, emp, rng, cfg=None):
    """[(kind, perturbed old-codec tokens)] at position t."""
    from polyzero.config import load_config
    from polyzero.model.actions import Q
    cfg = cfg or load_config()
    q, top = Q(tokens[0]["D"]), cfg["limits"]["torus_thickness"][1]
    from leaf_sibling_build import _shape_of  # noqa: F401  (same module as the frozen rule)
    real = tokens[t]
    out, seen = [], {json.dumps(real, sort_keys=True)}
    n_parts = sum(1 for x in tokens[:t] if x["t"] == "PART")
    if real["t"] not in ("BEGIN", "END"):
        for _ in range(200):
            if len([k for k, _ in out if k == "same"]) == SIBLINGS:
                break
            cand = emp.token(real["t"], rng, n_parts, tokens[0]["palette"])
            if cand is None or _sub(cand) != _sub(real):
                continue
            if isinstance(cand.get("thickness"), float):  # the frozen histogram has it raw; the codec bins it now
                cand["thickness"] = (q.unit(cand["thickness"], top)[0], 0.0)  # a bin centre, like every drawn field
            key = json.dumps(cand, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            out.append(("same", tokens[:t] + [cand] + tokens[t + 1:]))
    open_part = real["t"] in ("OP", "ARRAY", "MIRROR_OP", "PRE") and any(x["t"] == "PART" for x in tokens[:t])
    if open_part:  # early POSE: close the open part with its own POSE now
        end = next(j for j in range(t, len(tokens)) if tokens[j]["t"] == "POSE")
        if end > t:
            out.append(("early_pose", tokens[:t] + tokens[end:]))
    if real["t"] in ("PART", "OP", "ARRAY", "MIRROR_OP") and t > 1 and tokens[t - 1]["t"] == "POSE":
        out.append(("early_end", tokens[:t] + [{"t": "END"}]))
    return out


def label_program(name, prog, cfg, emp, c):
    """Label rows of one program. The perturbation is built in the step-7 table codec: the frozen rule draws a
    sibling in the STOP C codec space; it becomes a table-codec token by decoding the perturbed STOP C program and
    re-encoding it with the expert's D and part order (the token at t; its type and variant must match the expert's,
    else excluded and counted as `convert`); the
    labelled program is then table[:t] + [sibling] + table[t+1:] (early POSE: table[:t] + table[pose:]; early END:
    table[:t] + [END]), decoded with the table codec, built, scored. So the child the value head sees (the expert's
    table prefix + the sibling) is exactly the labelled program's prefix (R13)."""
    from polyzero.judge.soft import Target, score
    from polyzero.kernel import build
    from polyzero.model import actions as A
    tokens = A.encode(prog, cfg)  # the STOP C codec space of the frozen rule
    expert = A.decode(A.encode(prog, cfg, c=c), cfg, c=c)  # what is built in the table codec = the target
    target = Target(build(expert, cfg), expert, cfg)
    table = A.encode(expert, cfg, c=c)
    struct = [x["t"] for x in tokens] == [x["t"] for x in table]
    rng = random.Random(int(hashlib.sha256(name.encode()).hexdigest()[:16], 16))
    cand = list(range(1, len(tokens) - 1))
    positions = sorted(rng.sample(cand, min(POSITIONS, len(cand))))
    rows = []
    for t in positions:
        cls = classify(tokens, t)
        for kind, toks in siblings(tokens, t, emp, rng, cfg):
            row = {"name": name, "t": t, "class": cls, "kind": kind}
            try:
                if not struct:
                    raise ValueError("codecs differ in token structure")
                if kind == "same":
                    pert = A.decode(toks, cfg)  # parts p0.. in token order = the expert's order
                    new = A.encode(pert, cfg, c=c, d=table[0]["D"], order=[x.name for x in pert.parts])
                    sib = new[t]
                    if sib["t"] != table[t]["t"] or _sub(sib) != _sub(table[t]):
                        row.update(label=0.0, sibling=None, error="convert")
                        rows.append(row)
                        continue
                    lab = table[:t] + [sib] + table[t + 1:]
                elif kind == "early_pose":
                    end = next(j for j in range(t, len(table)) if table[j]["t"] == "POSE")
                    lab, sib = table[:t] + table[end:], table[end]
                else:
                    lab, sib = table[:t] + [{"t": "END"}], {"t": "END"}
                row["sibling"] = sib  # kept on a kernel error too: label 0 with its child (Q3)
                built_p = A.decode(lab, cfg, c=c)
                parts = build(built_p, cfg)
                row["label"] = round(float(score(parts, built_p, target, cfg, gates="none")["shape"]), 6)
                row["sibling"] = sib
                row["error"] = None
            except Exception as e:  # counted, label 0
                row.update(label=0.0, sibling=row.get("sibling"), error=type(e).__name__)
            rows.append(row)
    return rows


_W = {}


def _init():
    import torch
    torch.set_num_threads(1)
    from leaf_sibling_build import Empirical
    from polyzero.config import load_config
    from polyzero.model import fields as F
    _W.update(cfg=load_config(), c=F.codec_options(F.table()),
              emp=Empirical(json.loads((ROOT / HIST).read_bytes()), {}))


def _one(row):
    import time
    from polyzero import ir
    from polyzero.gen import generate
    from polyzero.kernel import width_nf
    t0 = time.process_time()
    rid = f"{row['kind']}/{row['budget']}/{row['preset']}/{row['seed']}"
    cfg = _W["cfg"]
    try:
        nf, _, _ = width_nf.normalise(generate(row["kind"], row["budget"], row["preset"], row["seed"], cfg), cfg,
                                      check=False)
        if ir.canonical_hash(nf, cfg) != row["hash"]:
            return rid, None, "hash_mismatch", time.process_time() - t0
        rows = label_program(rid, nf, cfg, _W["emp"], _W["c"])
    except Exception as e:  # noqa: BLE001 - counted
        return rid, None, f"error:{type(e).__name__}", time.process_time() - t0
    for r in rows:
        r["split"] = row["split"]
    return rid, rows, None, time.process_time() - t0


def dataset_main(a):
    """Dataset mode (Q3 at scale): train + val_a rows only (test, val_b, held_out refused: R7), a pool of workers,
    rows in input order; OUT and OUT.meta.json (counts, CPU s, the programs + hist sha256s)."""
    import multiprocessing as mp
    import time
    raw = (ROOT / HIST).read_bytes()
    if hashlib.sha256(raw).hexdigest() != HIST_SHA:
        raise SystemExit("token_field_hist.json sha256 differs from the frozen STOP C rule")
    splits = set(a.splits.split(","))
    if splits - {"train", "val_a"}:
        raise SystemExit("value labels: train and val_a only (R7)")
    rows = [json.loads(x) for x in Path(a.programs).read_text().splitlines()]
    rows = [r for r in rows if r["split"] in splits]
    if a.limit:
        rows = rows[:a.limit]
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    counts, cpu, t0 = Counter(), 0.0, time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool, out.open("w") as f:
        for n, (rid, got, err, sec) in enumerate(pool.imap(_one, rows, chunksize=2)):
            cpu += sec
            if err:
                counts[err] += 1
                continue
            counts["programs"] += 1
            for r in got:
                counts["labels"] += 1
                counts["error:" + r["error"] if r["error"] else "ok"] += 1
                f.write(json.dumps(r, sort_keys=True) + "\n")
            if (n + 1) % 200 == 0:
                f.flush()
                print(f"{n + 1}/{len(rows)} {dict(counts)} {time.time() - t0:.0f}s", flush=True)
    meta = {"rows": len(rows), "counts": dict(counts), "cpu_s": round(cpu, 1), "wall_s": round(time.time() - t0, 1),
            "workers": a.workers, "programs_sha256": hashlib.sha256(Path(a.programs).read_bytes()).hexdigest(),
            "hist_sha256": HIST_SHA, "splits": sorted(splits)}
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--programs", required=True, help="jsonl rows with name + program (dataset v0 final) or 'seen'")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", action="store_true",
                    help="--programs is a dataset programs.jsonl: rows regenerated + NF-hash checked (as precompute)")
    ap.add_argument("--splits", default="train,val_a")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if a.dataset:
        return dataset_main(a)
    raw = (ROOT / HIST).read_bytes()
    if hashlib.sha256(raw).hexdigest() != HIST_SHA:
        raise SystemExit("token_field_hist.json sha256 differs from the frozen STOP C rule")
    from leaf_sibling_build import Empirical
    from polyzero import ir
    from polyzero.config import load_config
    from polyzero.model import fields as F
    cfg = load_config()
    c = F.codec_options(F.table())
    emp = Empirical(json.loads(raw), {})
    if a.programs == "seen":
        from codec_bakeoff import _load, sources
        progs = [(n, _load(s, cfg)) for n, s in sources([], 0)]
    else:
        progs = []
        for line in open(a.programs):
            r = json.loads(line)
            if "targets/h1" in r.get("name", "") or "targets/h2" in r.get("name", ""):
                raise SystemExit("refusing a held-out program (R7)")
            progs.append((r["name"], ir.from_dict(r["program"])))
    if a.limit:
        progs = progs[:a.limit]
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with out.open("w") as f:
        for name, prog in progs:
            for r in label_program(name, prog, cfg, emp, c):
                counts[(r["kind"], r["error"] is not None)] += 1
                f.write(json.dumps(r, sort_keys=True) + "\n")
    print(json.dumps({f"{k}{' error' if e else ''}": v for (k, e), v in sorted(counts.items())}))


if __name__ == "__main__":
    main()
