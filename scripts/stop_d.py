"""STOP D (step-7 advisor review change 14, pre-registered; M2 plan step 7): one look at the test split.

  python scripts/stop_d.py --ckpt RUN/best.pt --programs OUT/programs.jsonl --manifest OUT/manifest.json
        --canaries OUT/canaries.jsonl --canaries-sha SHA --registration REG.json --out out/step7/stop_d/<run name>

Registration JSON (committed in git and unchanged for real runs):
  {
    "look_id": "...", "ckpt_sha256": "...", "programs_sha256": "...", "manifest_sha256": "...",
    "canaries_sha256": "...", "fields_sha256": "...", "preset": "nano15", "threads": 4,
    "test_count": N_TEST, "held_out_count": N_HELD
  }

Setup: the selected checkpoint; greedy decode (policy + residuals + masks; no refine, no value); fp32 on CPU, 4
threads, GPU hidden (refused otherwise); a clean tree (R11). Measurement: every test-split program once (regenerated +
NF-hash checked as the dataset was built); IoU = judge v1 mean orbit IoU (`iou_orbit`, judge res 128, the target's
rig) by the numpy reference kernel; any failure = 0 and counted (no decode, an IR / kernel error, a Fast gate).
Reported: mean test IoU (the bar: >= 0.85; the advisor gives PASS/FAIL from these rows), per family, kind and budget;
held-out kinds (split held_out: generator kinds never trained, report only); the 7; the 45 (targets/m1v2); the compute
re-check (decode seconds per program by budget). Canaries before and after (R5). One look: the output directory must
not exist, the look is reserved with O_EXCL under <git common dir>/polyzero_looks/<look_id>.json, and every run is
logged to out/step7/stop_d/LOOKS.jsonl. Never targets/h1, targets/h2.
"""
import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from polyzero import ir  # noqa: E402
from polyzero.config import load_config  # noqa: E402
from polyzero.model import fields as F  # noqa: E402
from polyzero.model import inputs  # noqa: E402
from polyzero.model.brain_v1 import load_weights, make  # noqa: E402
from polyzero.model.provenance import provenance, require_clean  # noqa: E402

BAR = 0.85
LOOKS = ROOT / "out/step7/stop_d/LOOKS.jsonl"
REQUIRED_REG_KEYS = (
    "look_id", "ckpt_sha256", "programs_sha256", "manifest_sha256",
    "canaries_sha256", "fields_sha256", "preset", "threads", "test_count", "held_out_count",
)


def _git(root, *args, text=True):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=text, check=True)


def _looks_dir(root=None):
    root = ROOT if root is None else root
    out = _git(root, "rev-parse", "--git-common-dir").stdout.strip()
    common = (Path(root) / out).resolve()
    return common / "polyzero_looks"


def _check_registration_git(path, root=None):
    """Verify the registration file is inside `root`, committed in HEAD, and unchanged in git."""
    root = ROOT if root is None else root
    reg_path = Path(path).resolve()
    root_res = Path(root).resolve()
    try:
        rel = reg_path.relative_to(root_res).as_posix()
    except ValueError:
        raise SystemExit(f"refusing: registration file must be inside repo {root_res}: {path}") from None
    try:
        head = _git(root_res, "show", f"HEAD:{rel}", text=False).stdout
    except subprocess.CalledProcessError:
        raise SystemExit(f"refusing: registration file is not committed in git HEAD: {rel}") from None
    if reg_path.read_bytes() != head:
        raise SystemExit(f"refusing: registration file has uncommitted changes: {rel}")
    return reg_path, head


def _load_and_verify_registration(a, root=None):
    """Load --registration FILE, verify git state and compare EVERY registered value before anything else."""
    root = ROOT if root is None else root
    reg_path, reg_bytes = _check_registration_git(a.registration, root=root)
    try:
        reg = json.loads(reg_bytes)
    except ValueError as e:
        raise SystemExit(f"refusing: invalid JSON in registration {a.registration}: {e}") from None
    if not isinstance(reg, dict):
        raise SystemExit(f"refusing: registration must be a JSON object: {a.registration}")
    missing = [k for k in REQUIRED_REG_KEYS if k not in reg]
    if missing:
        raise SystemExit(f"refusing: registration missing keys {missing}")

    look_id = reg["look_id"]
    if not isinstance(look_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", look_id) or look_id in (".", ".."):
        raise SystemExit(f"refusing: invalid look_id {look_id!r}")
    if reg["preset"] != "nano15":
        raise SystemExit(f"refusing: registration preset must be 'nano15', got {reg['preset']!r}")
    if type(reg["threads"]) is not int or reg["threads"] != 4:
        raise SystemExit(f"refusing: registration threads must be 4, got {reg['threads']!r}")
    if a.threads != reg["threads"]:
        raise SystemExit(f"refusing: --threads {a.threads} != registered {reg['threads']}")
    if type(reg["test_count"]) is not int or reg["test_count"] <= 0:
        raise SystemExit(f"refusing: registration test_count must be a positive int, got {reg['test_count']!r}")
    if type(reg["held_out_count"]) is not int or reg["held_out_count"] < 0:
        raise SystemExit(f"refusing: registration held_out_count must be a non-negative int, got {reg['held_out_count']!r}")

    actual = {
        "ckpt_sha256": inputs.sha256(a.ckpt),
        "programs_sha256": inputs.sha256(a.programs),
        "manifest_sha256": inputs.sha256(a.manifest),
        "canaries_sha256": inputs.sha256(a.canaries),
        "fields_sha256": inputs.sha256(F.TABLE),
    }
    for key, got in actual.items():
        if reg[key] != got:
            raise SystemExit(f"refusing: registration {key} mismatch ({got} != {reg[key]})")
    if a.canaries_sha != reg["canaries_sha256"]:
        raise SystemExit(f"refusing: --canaries-sha {a.canaries_sha} != registered {reg['canaries_sha256']}")

    manifest = json.loads(Path(a.manifest).read_text())
    if manifest.get("programs_sha256") != reg["programs_sha256"]:
        raise SystemExit("refusing: manifest programs_sha256 does not match registration")
    if manifest.get("canaries_sha256") != reg["canaries_sha256"]:
        raise SystemExit("refusing: manifest canaries_sha256 does not match registration")
    per_kind = manifest.get("per_kind") or {}
    man_test = sum(c.get("test", 0) for c in per_kind.values())
    man_held = sum(c.get("held_out", 0) for c in per_kind.values())
    if man_test != reg["test_count"]:
        raise SystemExit(f"refusing: manifest test count {man_test} != registered {reg['test_count']}")
    if man_held != reg["held_out_count"]:
        raise SystemExit(f"refusing: manifest held_out count {man_held} != registered {reg['held_out_count']}")

    z = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    if z.get("preset") != reg["preset"]:
        raise SystemExit(f"refusing: checkpoint preset {z.get('preset')!r} != registered {reg['preset']!r}")
    try:
        inputs.check_certified(z)
    except ValueError as e:
        raise SystemExit(f"refusing: {e}") from None
    return reg, reg_path, hashlib.sha256(reg_bytes).hexdigest(), actual, z


def _reserve_look(reg, reg_path, actual, a, prov, root=None):
    """Reserve <git common dir>/polyzero_looks/<look_id>.json with O_EXCL; refuse reused look_id or ckpt_sha256."""
    root = ROOT if root is None else root
    looks_dir = _looks_dir(root)
    looks_dir.mkdir(parents=True, exist_ok=True)
    look_id = reg["look_id"]
    ckpt_sha = actual["ckpt_sha256"]

    with (looks_dir.parent / "polyzero_looks.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for existing in sorted(looks_dir.glob("*.json")):
            try:
                doc = json.loads(existing.read_text())
            except Exception as e:  # noqa: BLE001
                raise SystemExit(f"refusing: unreadable look record {existing}: {e}") from None
            if not isinstance(doc, dict):
                raise SystemExit(f"refusing: malformed look record {existing}")
            if existing.stem == look_id or doc.get("look_id") == look_id:
                raise SystemExit(f"refusing: look_id {look_id!r} was already used (status={doc.get('status')!r})")
            if doc.get("ckpt_sha256") == ckpt_sha:
                raise SystemExit(f"refusing: checkpoint {ckpt_sha} was already used under look {doc.get('look_id')!r}")

        look_file = looks_dir / f"{look_id}.json"
        record = {
            "look_id": look_id,
            "status": "reserved",
            "bar_met": None,
            "ckpt_sha256": ckpt_sha,
            "programs_sha256": actual["programs_sha256"],
            "manifest_sha256": actual["manifest_sha256"],
            "canaries_sha256": actual["canaries_sha256"],
            "fields_sha256": actual["fields_sha256"],
            "preset": reg["preset"],
            "threads": a.threads,
            "test_count": reg["test_count"],
            "held_out_count": reg["held_out_count"],
            "registration": str(reg_path),
            "out": str(a.out),
            "ckpt": str(a.ckpt),
            "git": prov["git"],
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        try:
            fd = os.open(look_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            raise SystemExit(f"refusing: look_id {look_id!r} already exists") from None
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(record, indent=1, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return look_file


def _update_look(look_file, **updates):
    if look_file is None:
        return
    doc = json.loads(look_file.read_text())
    doc.update(updates)
    tmp = look_file.with_name(look_file.name + ".tmp")
    with open(tmp, "w") as f:
        f.write(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, look_file)


class _HashMismatch(ValueError):
    pass


def _regenerate(rid, row, cfg):
    from polyzero.gen import generate
    from polyzero.kernel import width_nf

    prog = generate(row["kind"], row["budget"], row["preset"], row["seed"], cfg)
    nf, _, _ = width_nf.normalise(prog, cfg, check=False)
    if ir.canonical_hash(nf, cfg) != row["hash"]:
        raise _HashMismatch(f"hash mismatch in {row['split']} for {rid}")
    return rid, nf, row


def _pool_init():
    global _WORKER_CFG
    torch.set_num_threads(1)
    _WORKER_CFG = load_config()


def _regenerate_job(item):
    return _regenerate(*item, _WORKER_CFG)


def _regenerate_all(items, cfg, workers=None, pool_from=500):
    """Every row regenerated and hash-checked, in order. A full dataset (~90k rows, ~6 h in one process) uses all cores."""
    if len(items) < pool_from:
        yield from (_regenerate(rid, row, cfg) for rid, row in items)
        return
    with mp.get_context("spawn").Pool(workers or os.cpu_count() or 1, initializer=_pool_init) as pool:
        yield from pool.imap(_regenerate_job, items, chunksize=16)


def _exam_programs(path, manifest, reg, cfg):
    _, by_id = inputs.check_programs_manifest(path, manifest)
    sets = {"test": [], "held_out": []}
    for program in _regenerate_all(list(by_id.items()), cfg):
        if program[2]["split"] in sets:
            sets[program[2]["split"]].append(program)
    for split, rows in sets.items():
        if len(rows) != reg[f"{split}_count"]:
            raise ValueError(f"{split} count {len(rows)} != registered {reg[f'{split}_count']}")
    return sets["test"], sets["held_out"]


def _smoke_programs(path, train_kinds, cfg, limit):
    from build_dataset_v0 import split_of

    out, bad, seen = [], 0, set()
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["kind"] not in train_kinds or split_of(row["seed"]) != "train":
                continue
            rid = f"{row['kind']}/{row['budget']}/{row['preset']}/{row['seed']}"
            if rid in seen:
                raise ValueError(f"duplicate program id in smoke: {rid}")
            seen.add(rid)
            try:
                out.append(_regenerate(rid, row, cfg))
            except _HashMismatch:
                bad += 1
            if limit and len(out) >= limit:
                break
    return out, bad


def files(folder, pattern):
    paths = sorted((ROOT / folder).glob(pattern))
    try:
        inputs.refuse_held_out(*paths)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    return [(f"{folder}/{p.stem}", ir.load(p), None) for p in paths]


def summary(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append(r["iou"])
    return {k: {"n": len(v), "mean_iou": sum(v) / len(v), "zero": sum(x == 0.0 for x in v)}
            for k, v in sorted(g.items())}


def _append_looks(entry):
    LOOKS.parent.mkdir(parents=True, exist_ok=True)
    with LOOKS.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--programs", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--canaries", required=True)
    ap.add_argument("--canaries-sha", required=True)
    ap.add_argument("--registration", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="dirty tree allowed, no LOOKS entry, train rows stand in for "
                    "test (--smoke-limit), good-only canaries allowed: never a result")
    ap.add_argument("--smoke-limit", type=int, default=4)
    a = ap.parse_args()
    if torch.cuda.is_available():
        raise SystemExit("refusing: hide the GPU (STOP D is fp32 on CPU)")
    try:
        inputs.refuse_held_out(a.ckpt, a.programs, a.manifest, a.canaries, a.out, a.registration)
    except ValueError as e:
        raise SystemExit(str(e)) from None

    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: one look per run directory")

    reg = look_file = z = None
    if not a.smoke:
        require_clean()
        if not a.registration:
            raise SystemExit("refusing: real STOP D requires --registration FILE")
        reg, reg_path, reg_sha, actual, z = _load_and_verify_registration(a)

    prov = provenance(ckpt=a.ckpt, programs=a.programs, manifest=a.manifest, canaries=a.canaries)
    if reg is not None:
        prov["look_id"] = reg["look_id"]
        prov["registration_sha256"] = reg_sha
        look_file = _reserve_look(reg, reg_path, actual, a, prov)

    c0 = None
    out_created = False
    started_decode = False
    before_decode_status = "void_before_decode"
    try:
        out.mkdir(parents=True)
        out_created = True
        torch.set_num_threads(a.threads)
        from canary_check import check
        from build_dataset_v0 import kinds_v1
        from eval_step7 import decode_score
        cfg = load_config()
        train_k, held_k = kinds_v1()
        family = {k: f for k, (f, _) in {**train_k, **held_k}.items()}

        if not a.smoke:
            _append_looks({"look_id": reg["look_id"], "status": "reserved", "out": str(out), "ckpt": a.ckpt,
                           "ckpt_sha256": prov["ckpt_sha256"], "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                           "git": prov["git"]})

        c0 = check(a.canaries, a.canaries_sha, workers=a.threads, require_both=not a.smoke)
        (out / "canary_before.json").write_text(json.dumps(c0))
        if not c0["ok"]:
            before_decode_status = "void_canary_before"
            raise SystemExit("canary miss before STOP D (R5)")

        if z is None:
            z = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        model = make(z["preset"], cfg)
        load_weights(model, z["model"])
        model.eval()

        bad_test = 0
        if a.smoke:
            test, bad_test = _smoke_programs(a.programs, train_k, cfg, a.smoke_limit)
            held = []
            seven = files("examples", "[0-9a-z]*.yaml")[:a.smoke_limit]
            m1v2 = files("targets/m1v2", "[0-9]*.yaml")[:a.smoke_limit]
        else:
            test, held = _exam_programs(a.programs, a.manifest, reg, cfg)
            seven = files("examples", "[0-9a-z]*.yaml")
            m1v2 = files("targets/m1v2", "[0-9]*.yaml")
            if len(seven) != 7:
                raise ValueError(f"expected 7 examples, found {len(seven)}")
            if len(m1v2) != 45:
                raise ValueError(f"expected 45 targets/m1v2, found {len(m1v2)}")

        sets = [("test", test), ("held_out", held), ("seven", seven), ("m1v2", m1v2)]
        rows = []
        with (out / "rows.jsonl").open("w") as f:
            for set_name, progs in sets:
                for name, prog, src in progs:
                    started_decode = True
                    row = dict(decode_score(model, name, prog, cfg), set=set_name, ckpt_step=z.get("step"))
                    if src:
                        row.update(kind=src["kind"], budget=src["budget"], preset=src["preset"],
                                   family=family.get(src["kind"]))
                    rows.append(row)
                    f.write(json.dumps(row) + "\n")
                    f.flush()
        c1 = check(a.canaries, a.canaries_sha, workers=a.threads, require_both=not a.smoke)
        (out / "canary_after.json").write_text(json.dumps(c1))
    except (Exception, SystemExit, KeyboardInterrupt) as e:
        if not a.smoke:
            status = "void_error" if started_decode else before_decode_status
            canaries_ok = [c0.get("ok") if c0 is not None else None, None]
            _update_look(look_file, status=status, bar_met=None, error=str(e), canaries_ok=canaries_ok,
                         finished_time=time.strftime("%Y-%m-%dT%H:%M:%S"))
            if out_created:
                (out / "summary.json").write_text(json.dumps({
                    "bar": BAR, "status": status, "bar_met": None, "error": str(e),
                    "canaries_ok": canaries_ok, "smoke": False, "provenance": prov,
                }, indent=1))
            if status == "void_before_decode" and not isinstance(e, KeyboardInterrupt):
                raise SystemExit(f"void_before_decode: {e}") from None
        raise

    by_set = {s: [r for r in rows if r["set"] == s] for s, _ in sets}
    t = by_set["test"]
    mean = sum(r["iou"] for r in t) / len(t) if t else 0.0
    zero = defaultdict(int)
    for r in t:
        if r["iou"] == 0.0:
            zero[r["error"] or ",".join(sorted(set(r["gate"]))) or "zero_iou"] += 1
    secs = defaultdict(list)
    for r in t:
        secs[r["budget"]].append(r["seconds"])

    is_void = a.smoke or (not c0["ok"]) or (not c1["ok"]) or (bad_test > 0) or (not t)
    bar_met = None if is_void else (mean >= BAR)
    if a.smoke:
        status = "smoke"
    elif not c1["ok"]:
        status = "void_canary_after"
    elif bad_test > 0 or not t:
        status = "void"
    else:
        status = "passed" if bar_met else "failed"

    res = {"bar": BAR, "status": status, "test_n": len(t), "test_mean_iou": mean, "bar_met": bar_met,
           "test_hash_mismatch": bad_test, "held_hash_mismatch": 0, "test_zero_reasons": dict(zero),
           "test_by_family": summary(t, lambda r: r["family"]), "test_by_kind": summary(t, lambda r: r["kind"]),
           "test_by_budget": summary(t, lambda r: r["budget"]),
           "held_out_by_kind": summary(by_set["held_out"], lambda r: r["kind"]),
           "seven": summary(by_set["seven"], lambda r: r["name"]), "m1v2": summary(by_set["m1v2"], lambda r: "all"),
           "compute": {b: {"n": len(v), "mean_s": round(statistics.mean(v), 3),
                           "p95_s": round(sorted(v)[int(0.95 * (len(v) - 1))], 3)} for b, v in sorted(secs.items())},
           "canaries_ok": [c0["ok"], c1["ok"]], "smoke": a.smoke, "provenance": prov, "ckpt_step": z.get("step"),
           "threads": a.threads}
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({
        "status": status, "test_n": res["test_n"], "test_mean_iou": round(mean, 5),
        "bar_met": res["bar_met"], "test_zero_reasons": res["test_zero_reasons"],
        "canaries_ok": res["canaries_ok"],
    }))
    if not a.smoke:
        _update_look(look_file, status=status, bar_met=bar_met, test_n=len(t), test_mean_iou=mean,
                     canaries_ok=[c0["ok"], c1["ok"]], finished_time=time.strftime("%Y-%m-%dT%H:%M:%S"))
        _append_looks({"look_id": reg["look_id"], "status": status, "bar_met": bar_met,
                       "test_n": len(t), "test_mean_iou": round(mean, 5), "out": str(out),
                       "ckpt_sha256": prov["ckpt_sha256"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    if not c1["ok"]:
        raise SystemExit("canary miss after STOP D (R5): the run is void")


if __name__ == "__main__":
    main()
