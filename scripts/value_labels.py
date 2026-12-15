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
    import numpy as np  # noqa: F401
    from polyzero.judge.soft import Target, score
    from polyzero.kernel import build
    from polyzero.model import actions as A
    tokens = A.encode(prog, cfg)  # the STOP C codec space of the frozen rule
    expert = A.decode(A.encode(prog, cfg, c=c), cfg, c=c)  # what is built in the table codec = the target
    target = Target(build(expert, cfg), expert, cfg)
    rng = random.Random(int(hashlib.sha256(name.encode()).hexdigest()[:16], 16))
    cand = list(range(1, len(tokens) - 1))
    positions = sorted(rng.sample(cand, min(POSITIONS, len(cand))))
    rows = []
    for t in positions:
        cls = classify(tokens, t)
        for kind, toks in siblings(tokens, t, emp, rng, cfg):
            row = {"name": name, "t": t, "class": cls, "kind": kind}
            try:
                p = A.decode(toks, cfg)
                new = A.encode(p, cfg, c=c)
                built_p = A.decode(new, cfg, c=c)
                parts = build(built_p, cfg)
                row["label"] = round(float(score(parts, built_p, target, cfg, gates="none")["shape"]), 6)
                row["sibling"] = new[t] if t < len(new) else {"t": "END"}
                row["error"] = None
            except Exception as e:  # counted, label 0
                row.update(label=0.0, sibling=None, error=type(e).__name__)
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--programs", required=True, help="jsonl rows with name + program (dataset v0 final) or 'seen'")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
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
