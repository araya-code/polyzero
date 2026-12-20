"""M2 step 6 dataset v0, program selection (advisor 15 Dec items 10-15; D45 R7; D53 R5/R11/R13).

Stage `candidates`: for every train kind, budget and preset cell, its own seed stream (seed 0, 1, 2, ...): generate,
build, full Judge gates (a failure is a yield miss), width NF (D52 O1; repairs counted per kind; a program that is not
normal after NF is excluded and counted, R13), NF canonical hash (dedupe within the cell stream, duplicates counted).
Kept until the cell has its quota x --over (headroom for contamination drops) or 5 x quota seeds were tried (advisor:
cap, shortfall recorded). Held-out kinds: 1k each, seed stream offset 1,000,000 (never trained). Canaries (R5): per
family up to 16 known-good (seed stream offset 2,000,000, passing) + 16 known-bad over at least four gate reasons,
with at most half natural gate failures and the rest deterministic corruptions of passing canary jobs. Canaries are
frozen with a sha and excluded from training.
  -> OUT/candidates.jsonl, OUT/canaries.jsonl, OUT/candidates_meta.json, OUT/candidates.progress.json

Contamination (between the stages): scripts/gen_contamination.py on candidates.jsonl, --refs seen (Claude) and
--refs held (Arjun) -> drop files of program ids; the drop lists are applied mechanically and never displayed.

Stage `final`: apply the drop files; per cell keep candidates in seed order up to the quota; split by seed residue
(s mod 40: 0-35 train, 36 val-A, 37 val-B, 38-39 test); duplicates across cells (same NF hash) keep the first by
(kind, budget, preset, seed). -> OUT/programs.jsonl (id, split, cell, NF hash), OUT/manifest.json (every sha256:
generator files, kinds_v1, actions.py, config, width_nf, this script, inputs; counts per kind/split; shortfalls).

Quotas (item 12): total = round(--train / 0.9); uniform over train kinds, then uniform over each kind's budgets;
presets plain 20 / varied 50 / hard 30 %, plain capped at the number of distinct NF hashes in its first 200 seeds
(the rest goes to varied).
"""
import argparse
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from polyzero.gen.judge_fast import (
    CANARY_OFFSET, candidates_caller, collect_measures, evaluate as crosscheck, near_limit,
    set_backend as set_hidden_backend, with_job as _with_job, xcheck_by_job,
)

PRESET_SHARE = {"plain": 0.20, "varied": 0.50, "hard": 0.30}
HELD_OFFSET = 1_000_000
SPLITS = [("train", range(0, 36)), ("val_a", range(36, 37)), ("val_b", range(37, 38)), ("test", range(38, 40))]
SHELL_MAX = 0.90
SHELL_FLAG_RATE = 0.05
CANDIDATE_FILES = {"candidates.jsonl": "candidates_sha256", "canaries.jsonl": "canaries_sha256"}
CANDIDATE_PROGRESS = "candidates.progress.json"
BUILD_SCRIPT = "scripts/build_dataset_v0.py"
CODE_PACKAGES = ("gen", "ir", "judge", "kernel", "render")


def split_of(seed):
    r = seed % 40
    return next(n for n, rr in SPLITS if r in rr)


def kinds_v1():
    d = yaml.safe_load((ROOT / "docs/m2/kinds_v1.yaml").read_text())["families"]
    train = {k["name"]: (f, k["budgets"]) for f, v in d.items() for k in v["train"]}
    held = {k["name"]: (f, k["budgets"]) for f, v in d.items() for k in v["held_out"]}
    return train, held


_CFG = None


def _init(judge_raster="torch", judge_hidden="numpy"):
    global _CFG
    import torch
    torch.set_num_threads(1)  # advisor ruling Q2: one thread per worker (rows must not depend on the worker count)
    from polyzero.gen.grammar import config
    from polyzero.render import raster
    _CFG = config()  # the generators' own config (as polyzero.gen.report)
    raster.set_backend(judge_raster)  # refused unless this script; native refuses a stale / absent library
    set_hidden_backend(judge_hidden)


def evaluate(job):
    """(kind, budget, preset, seed[, force_both[, corrupt]]) -> row. On the native backend the
    cross-check rule of ruling Q1 re-runs the job with backend "both" (raw buffers compared, torch's used) when
    xcheck_by_job, force_both, or the native row passed within 10 % of a hidden limit; a different row or buffer raises
    RasterMismatch, which voids the run."""
    row, reason = crosscheck(job, _evaluate, _CFG, pass_field="ok", force=len(job) > 4 and job[4])
    return dict(row, xcheck=reason) if reason is not None else row


def _check_frozen_codec(nf, cfg, measures):
    """Validate `nf` with the frozen table codec: encode, decode, table/legality/rule-B width masks, build, gates.

    Returns None when valid, or a specific reason string; propagates RasterMismatch.
    """
    from polyzero.ir.schema import Part
    from polyzero.judge import hidden
    from polyzero.judge.checks import check
    from polyzero.kernel import build
    from polyzero.kernel.build import _local
    from polyzero.kernel.width_fit import op_wmax
    from polyzero.model import fields as F
    from polyzero.model import legality as L
    from polyzero.model import width_mask as W
    from polyzero.model.actions import decode, encode
    from polyzero.model.samples import _body_ops
    from polyzero.render import raster

    t = F.table()
    c = F.codec_options(t)
    try:
        tokens = encode(nf, cfg, c=c)
    except Exception:  # noqa: BLE001
        return "codec:encode"
    try:
        dec = decode(tokens, cfg, residuals=True, c=c)
    except Exception:  # noqa: BLE001
        return "codec:decode"
    try:
        dec_tokens = encode(dec, cfg, c=c)
    except Exception:  # noqa: BLE001
        return "codec:encode"

    if reason := F.check_roundtrip(tokens, cfg, c, decoded=dec):
        return reason
    if reason := F.check_roundtrip(dec_tokens, cfg, c):
        return reason

    if L.check_tokens(tokens, t, cfg) or L.check_tokens(dec_tokens, t, cfg):
        return "codec:legality"

    d = dec_tokens[0]["D"]
    part_idx = -1
    part_start = None
    body = None
    for i in range(1, len(dec_tokens)):
        tok = dec_tokens[i]
        typ = tok["t"]
        if typ == "PART":
            part_idx += 1
            part_start = i
            end = next(j for j in range(part_start, len(dec_tokens)) if dec_tokens[j]["t"] == "POSE")
            has_pre = any(x["t"] == "PRE" for x in dec_tokens[part_start:end])
            body = _body_ops(dec.parts[part_idx], has_pre)
            continue
        if typ == "OP":
            base = ("width" if tok["kind"] in ("inset", "bevel")
                    else ("inset" if tok["kind"] == "extrude" and tok["inset"] is not None else None))
            if base is not None and (typ, tok["kind"], base) in L.WIDTH_FIELDS:
                m = i - part_start - 1
                local_ops = [o for o in body[:m] if o is not None]
                sel = tok["edges"] if tok["kind"] == "bevel" else tok["faces"]
                try:
                    mesh, _ = _local(Part("open", local_ops, None, 0, 0, "none"), cfg)
                    wmax, info = op_wmax(mesh, tok["kind"], sel, cfg, W.top_width(d, c), W.edges(d, c))
                    if not (wmax is None and info.get("empty")):
                        mask = L.field_mask(dec_tokens[:i], "OP", base, t, d=d, wmax=wmax, c=c, kind=tok["kind"])
                        k = tok[base]["bin"][0]
                        if not mask[k]:
                            return "codec:width_mask"
                        dec_op = body[m]
                        if dec_op is not None:
                            W.check_real(d, wmax, dec_op.params[base], c)
                except Exception:  # noqa: BLE001
                    return "codec:width_mask"

    try:
        dec_parts = build(dec, cfg)
    except Exception:  # noqa: BLE001
        return "codec:build"
    try:
        start_m = len(measures)
        dec_fails = check(dec_parts, dec, cfg)
        dec_measures = measures[start_m:]
        if not dec_fails and not dec_measures and dec_parts:
            dec_measures = [hidden.measure(dec_parts, cfg)]
    except raster.RasterMismatch:
        raise
    except Exception:  # noqa: BLE001
        return "codec:build"
    if dec_fails:
        return "codec:gate"
    if any(m["shell"] > SHELL_MAX for m in dec_measures):
        return "shell_filter"
    return None


def _evaluate(job, measures=None):
    """(kind, budget, preset, seed[, force_both[, corrupt]]) -> row. ok = generated, all Judge gates pass,
    shell <= 0.90, width NF is normal and still passes the gates, and the NF program's frozen table codec round trip
    passes legality, rule-B width masks, build and gates."""
    if measures is None:
        with collect_measures() as observed:
            return _evaluate(job, observed)
    from polyzero import ir
    from polyzero.data.corrupt import CORRUPTIONS, NotApplicable
    from polyzero.gen import generate
    from polyzero.judge import hidden
    from polyzero.judge.checks import check
    from polyzero.kernel import build, width_nf
    from polyzero.render import raster
    k, b, p, s = job[:4]
    corruption = job[5] if len(job) == 6 else None
    row = {"kind": k, "budget": b, "preset": p, "seed": s}
    if corruption is not None:
        row["corrupt"] = corruption
    try:
        prog = generate(k, b, p, s, _CFG)
        if corruption is not None:
            prog = CORRUPTIONS[corruption](prog, _CFG)
        parts = build(prog, _CFG)
        start_m = len(measures)
        fails = [f.code for f in check(parts, prog, _CFG)]
        prog_measures = measures[start_m:]
        if not fails and not prog_measures and parts:
            prog_measures = [hidden.measure(parts, _CFG)]
    except NotApplicable:
        row.update(ok=False, reason="not_applicable")
        return row
    except raster.RasterMismatch as e:
        raise _with_job(e, job) from None
    except Exception as e:  # noqa: BLE001 - a generator or kernel error is a yield miss, counted by type
        row.update(ok=False, reason=f"error:{type(e).__name__}")
        return row
    if fails:  # raw canonical hash: a known-bad canary is excluded from the data by it too (advisor ruling Q4)
        row.update(ok=False, reason="gate:" + ",".join(sorted(set(fails))), raw_hash=ir.canonical_hash(prog, _CFG))
        return row
    if any(m["shell"] > SHELL_MAX for m in prog_measures):
        row.update(ok=False, reason="shell_filter")
        return row
    try:
        nf, _, counts = width_nf.normalise(prog, _CFG, check=False)
    except width_nf.NFError:
        row.update(ok=False, reason="nf_error")
        return row
    row["nf_repairs"] = int(sum(v for v in counts.values()))
    try:
        nf_parts = build(nf, _CFG)
        start_m = len(measures)
        nf_fails = check(nf_parts, nf, _CFG)
        nf_measures = measures[start_m:]
        if not nf_fails and not nf_measures and nf_parts:
            nf_measures = [hidden.measure(nf_parts, _CFG)]
    except raster.RasterMismatch as e:
        raise _with_job(e, job) from None
    if not width_nf.is_normal(nf, _CFG) or nf_fails:
        row.update(ok=False, reason="nf_gate")
        return row
    if any(m["shell"] > SHELL_MAX for m in nf_measures):
        row.update(ok=False, reason="shell_filter")
        return row
    try:
        codec_err = _check_frozen_codec(nf, _CFG, measures)
    except raster.RasterMismatch as e:
        raise _with_job(e, job) from None
    if codec_err is not None:
        row.update(ok=False, reason=codec_err)
        return row
    row.update(ok=True, hash=ir.canonical_hash(nf, _CFG))
    return row


def quotas(train_kinds, total, plain_cap):
    q = {}
    per_kind = total / len(train_kinds)
    for k, (_, budgets) in sorted(train_kinds.items()):
        for b in budgets:
            cell = per_kind / len(budgets)
            plain = min(round(cell * PRESET_SHARE["plain"]), plain_cap.get((k, b), 10**9))
            hard = round(cell * PRESET_SHARE["hard"])
            q[(k, b, "plain")], q[(k, b, "hard")] = plain, hard
            q[(k, b, "varied")] = round(cell) - plain - hard
    return q


def next_chunk(deficit, ok, seen, workers):
    """Seeds to evaluate next (advisor ruling 0, 15 Dec): the deficit over the yield so far plus one per worker, at
    least 8 per worker. The old rule max(64, 2 x deficit) evaluated ~2x the rows a cell keeps."""
    return max(8 * workers, math.ceil(deficit * (seen + 1) / (ok + 1)) + workers)


def _evaluate_indexed(item):
    index, job = item
    return index, evaluate(job)


def evaluate_batch(pool, jobs):
    """Observe worker failures immediately and return successful rows in submission order."""
    from polyzero.render import raster

    rows = [None] * len(jobs)
    try:
        for index, row in pool.imap_unordered(_evaluate_indexed, enumerate(jobs)):
            rows[index] = row
    except raster.RasterMismatch:
        pool.terminate()
        raise
    return rows


def stream(pool, cell, offset, want, cap, log, cache=None, workers=4, chunk=next_chunk, seen=None):
    """Seed stream of one cell from `offset`: evaluate in chunks until `want` distinct ok rows or `cap` seeds.
    `cache` (seed -> row of this cell, e.g. the plain probe's rows): those seeds are not evaluated again. evaluate() is
    a pure function of (kind, budget, preset, seed), so the stream is the same with or without it, and for any
    `chunk` rule: rows past the last needed seed are trimmed (tested). `seen` (hashes the cell already holds) lets the
    top-up continue a stream: segment + segment = one stream (tested)."""
    if want <= 0:  # a small build can give a cell the quota 0: no rows, and not short
        return [], False
    k, b, p = cell
    cache = cache or {}
    rows, seen, s = [], set(seen or ()), offset
    while sum(r["ok"] for r in rows) < want and s - offset < cap:
        ok = sum(r["ok"] for r in rows)
        n = min(chunk(want - ok, ok, len(rows), workers), offset + cap - s)
        todo = [x for x in range(s, s + n) if x not in cache]
        got = {row["seed"]: row for row in evaluate_batch(pool, [(k, b, p, x) for x in todo])}
        for r in (dict(cache[x]) if x in cache else got[x] for x in range(s, s + n)):
            if r["ok"]:
                if r["hash"] in seen:
                    r.update(ok=False, reason="duplicate_in_cell")
                else:
                    seen.add(r["hash"])
            rows.append(r)
        s += n
    ok = [r for r in rows if r["ok"]][:want]
    last = ok[-1]["seed"] if len(ok) == want else s - 1
    return [r for r in rows if r["seed"] <= last], len(ok) < want


def good_canary_jobs(kinds, train, n=32):
    """The known-good canary jobs of one family: spread over its kinds x budgets x presets (advisor ruling Q4)."""
    cells = [(k, b, p) for k in kinds for b in train[k][1] for p in PRESET_SHARE]
    pick = [cells[j * len(cells) // n] if len(cells) >= n else cells[j % len(cells)] for j in range(n)]
    return [c + (CANARY_OFFSET + j,) for j, c in enumerate(pick)]


def pick_canaries(good_rows, bad_rows, per_family=16):
    """good: the first `per_family` passing rows with distinct NF hashes; bad: round robin over the failure reasons
    (sorted), distinct raw hashes, `per_family` at most. Both in a deterministic order."""
    good, seen = [], set()
    for r in good_rows:
        if r["ok"] and r["hash"] not in seen and len(good) < per_family:
            seen.add(r["hash"])
            good.append(r)
    by = defaultdict(list)
    for r in bad_rows:
        by[r["reason"]].append(r)
    bad, i = [], 0
    while len(bad) < per_family and any(i < len(v) for v in by.values()):
        for reason in sorted(by):
            if i < len(by[reason]) and len(bad) < per_family and by[reason][i]["raw_hash"] not in seen:
                seen.add(by[reason][i]["raw_hash"])
                bad.append(by[reason][i])
        i += 1
    return good, bad


def canary_job(row, force=False):
    """Replay a canary, including its corruption if present in the frozen row."""
    job = (row["kind"], row["budget"], row["preset"], row["seed"])
    if "corrupt" in row:
        return job + (force, row["corrupt"])
    return job + (True,) if force else job


def bad_canaries(natural, synthetic, per_family=16, min_reasons=4, *, family=None):
    """Pick distinct gate failures from one family, using at most half natural rows."""
    from polyzero.data.corrupt import CORRUPTIONS
    _, bad = pick_canaries([], natural, per_family=per_family // 2)
    seen = {r["raw_hash"] for r in bad}
    by = {name: [] for name in CORRUPTIONS}
    for row in synthetic:
        if not row["ok"] and row["reason"].startswith("gate:"):
            by[row["corrupt"]].append(row)
    queues = [iter(rows) for rows in by.values()]
    while queues and len(bad) < per_family:
        for queue in queues[:]:
            row = next((r for r in queue if r["raw_hash"] not in seen), None)
            if row is None:
                queues.remove(queue)
                continue
            bad.append(row)
            seen.add(row["raw_hash"])
            if len(bad) == per_family:
                break
    reasons = {r["reason"] for r in bad}
    if len(bad) < per_family or len(reasons) < min_reasons:
        if family is None:
            sample = next(iter(natural or synthetic), {})
            train, held = kinds_v1()
            family = (train.get(sample.get("kind")) or held.get(sample.get("kind")) or ("unknown family",))[0]
        raise RuntimeError(f"{family}: {len(bad)}/{per_family} bad canaries, "
                           f"{len(reasons)}/{min_reasons} distinct gate reasons")
    return bad


def family_canaries(pool, kinds, train, natural):
    """Build good and bad canaries from one family's offset stream."""
    from polyzero.data.corrupt import CORRUPTIONS
    good_rows = evaluate_batch(pool, good_canary_jobs(kinds, train))
    good, _ = pick_canaries(good_rows, [])
    jobs = [canary_job(dict(r, corrupt=name)) for r in good_rows if r["ok"] for name in CORRUPTIONS]
    synthetic = evaluate_batch(pool, jobs)
    good_hashes = {r["hash"] for r in good}
    bad = bad_canaries([r for r in natural if r["raw_hash"] not in good_hashes],
                       [r for r in synthetic if r.get("raw_hash") not in good_hashes],
                       family=train[kinds[0]][0])
    return good, bad


def _publish_json(path, record, dir_fd):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as fh:
        tmp = Path(fh.name)
        try:
            json.dump(record, fh, indent=1, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
            fh.close()
            os.replace(tmp, path)
            os.fsync(dir_fd)
        finally:
            tmp.unlink(missing_ok=True)


def _legacy_code_shas(base_commit, current):
    def git(*args):
        result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
        if result.returncode:
            raise SystemExit(f"refusing: cannot verify resume base commit ({' '.join(args)})")
        return result.stdout

    commit = git("rev-parse", "--verify", "--end-of-options", f"{base_commit}^{{commit}}").decode().strip()
    packages = [f"polyzero/{p}/" for p in CODE_PACKAGES]
    paths = git("ls-tree", "-r", "-z", "--name-only", commit, "--", *packages).decode().split("\0")
    removed = sorted(p for p in paths if p.endswith(".py") and p not in current)
    if removed:
        raise SystemExit(f"refusing: code sha256 differs for {removed[:5]}")
    baseline = {}
    for path, digest in current.items():
        baseline[path] = hashlib.sha256(git("show", f"{commit}:{path}")).hexdigest()
        if path != BUILD_SCRIPT and baseline[path] != digest:
            raise SystemExit(f"refusing: code sha256 differs for {path}")
    return {"base_commit": commit, "code_sha256": baseline}


def _resume_progress(path, base_commit, args, code, native):
    empty_prefix = [0, hashlib.sha256().hexdigest()]
    try:
        progress = json.loads(path.read_bytes())
    except FileNotFoundError:
        if not base_commit:
            raise SystemExit("refusing: no candidate progress record (legacy runs need --resume-base-commit)") from None
        return _legacy_code_shas(base_commit, code)
    except (UnicodeError, ValueError):
        raise SystemExit("refusing: invalid candidate progress record") from None
    try:
        prefixes = progress["prefixes"]
        plan = progress["plan"]
        if (progress["version"] != 1 or prefixes[0] != empty_prefix
                or len(prefixes) > (1 if plan is None else len(plan["cells"]) + 1)
                or any(type(size) is not int or size < 0 or not isinstance(digest, str) or len(digest) != 64
                       for size, digest in prefixes)
                or any(left[0] > right[0] for left, right in zip(prefixes, prefixes[1:]))
                or not progress["code_sha256"][BUILD_SCRIPT]):
            raise ValueError
        old_code = progress["code_sha256"]
        if progress["args"] != args:
            raise SystemExit("refusing: candidate arguments differ from progress record")
        if progress["native"] != native:
            raise SystemExit("refusing: native Judge provenance differs from progress record")
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        raise SystemExit("refusing: invalid candidate progress record") from None
    diff = sorted(p for p in (old_code.keys() | code.keys()) - {BUILD_SCRIPT} if old_code.get(p) != code.get(p))
    if diff:
        raise SystemExit(f"refusing: code sha256 differs for {diff[:5]}")
    return progress


def _candidate_lines(fh, end):
    while fh.tell() < end:
        line = fh.readline(end - fh.tell())
        if not line.endswith(b"\n"):
            break  # legacy output can end inside a row
        try:
            row = json.loads(line)
            cell = tuple(row[k] for k in ("kind", "budget", "preset"))
            if type(row["seed"]) is not int or type(row["ok"]) is not bool:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise SystemExit("refusing: invalid candidate row") from None
        yield line, row, cell


def _recover_candidate_cells(fh, cells, saved):
    """Return the complete prefix, its per-cell byte offsets and its running digest."""
    end = os.fstat(fh.fileno()).st_size
    if saved is not None:
        # The newest checkpoint may extend past EOF after a truncation. Only authenticated prefixes survive.
        saved = [prefix for prefix in saved if prefix[0] <= end]
        end = saved[-1][0]
        cells = cells[:len(saved) - 1]
    lines = _candidate_lines(fh, end)
    pending = next(lines, None)
    digest = hashlib.sha256()
    prefixes, kept = [[0, digest.hexdigest()]], []
    for cell, off, want, cap, role in cells:
        if saved is None and pending is None:
            break
        rows, count, size = [], 0, prefixes[-1][0]
        cell_digest = digest.copy()
        while pending is not None and pending[2] == cell:
            line, row, _ = pending
            if (row.get("role") != role or row["seed"] != off + len(rows)
                    or len(rows) >= cap or count >= want):
                raise SystemExit(f"refusing: candidate rows disagree with quota or cell order for {'/'.join(cell)}")
            rows.append(row)
            count += row["ok"]
            size += len(line)
            cell_digest.update(line)
            pending = next(lines, None)
        if saved is None and rows and pending is None:
            break  # a legacy cell without a following cell has no completion witness
        if want > 0 and not (count == want and rows[-1]["ok"] or len(rows) == cap):
            raise SystemExit(f"refusing: candidate rows disagree with quota or cell order for {'/'.join(cell)}")
        kept.append(rows)
        digest = cell_digest
        prefixes.append([size, digest.hexdigest()])
    if pending is not None:
        raise SystemExit("refusing: unexpected candidate cell after the planned cells")
    if saved is not None and prefixes != saved:
        raise SystemExit("refusing: candidate prefix sha256 or cell boundaries differ from progress record")
    return kept, prefixes, digest


def _invalidate_candidates(out):
    for name in ("candidates_meta.json", "topup.jsonl", "topup_programs.jsonl"):
        (out / name).unlink(missing_ok=True)


def candidates(a):
    if a.judge_hidden == "native":
        if a.judge_raster != "native":
            raise SystemExit("--judge-hidden native requires --judge-raster native")
        if not candidates_caller():
            raise SystemExit("native hidden geometry requires scripts/build_dataset_v0.py as the main script")
    out = Path(a.out)
    from polyzero.model.inputs import refuse_held_out
    try:
        refuse_held_out(out, *(out / name for name in (*CANDIDATE_FILES, CANDIDATE_PROGRESS)))
    except ValueError as e:
        raise SystemExit(str(e)) from None
    out.mkdir(parents=True, exist_ok=True)
    dir_fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(dir_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"refusing: another candidates writer is using {out}") from None
        _build_candidates(a, out, dir_fd)
    finally:
        os.close(dir_fd)


def _build_candidates(a, out, dir_fd):
    resume = getattr(a, "resume", False)
    path = out / "candidates.jsonl"
    progress_path = out / CANDIDATE_PROGRESS
    if not resume:
        _invalidate_candidates(out)
        progress_path.unlink(missing_ok=True)
    args = {key: getattr(a, key) for key in ("train", "held", "over", "workers", "judge_raster", "judge_hidden",
                                            "plain_probe", "kinds", "allow_missing")}
    code = _code_shas()
    from polyzero.gen import registry
    train, held = kinds_v1()
    reg = registry()
    if a.kinds:  # a practice build: the other train kinds count as missing, so it can never pass for the real set
        if not a.allow_missing or not set(a.kinds) <= set(train):
            sys.exit("--kinds needs --allow-missing and train kinds of kinds_v1")
        reg = {k: v for k, v in reg.items() if k in a.kinds or k in held}
    missing = sorted(set(train) - set(reg))
    if missing and not a.allow_missing:
        sys.exit(f"kinds not in the registry: {missing}")
    train = {k: v for k, v in train.items() if k in reg}
    held = {k: v for k, v in held.items() if k in reg}
    total = round(a.train / 0.9)
    ctx = mp.get_context("spawn")
    t0 = time.time()
    meta = {"train": a.train, "total": total, "over": a.over, "kinds": sorted(train), "held_kinds": sorted(held),
            "missing_kinds": missing, "shortfall": {}, "plain_cap": {}}
    meta["judge_raster"] = a.judge_raster
    meta["judge_hidden"] = a.judge_hidden
    if a.judge_raster != "torch":
        from polyzero import native
        if native.lib() is None:
            raise SystemExit(f"native Judge unavailable: {native.why_not()}")
        meta["native"] = native.provenance()
    if resume:
        progress = _resume_progress(progress_path, getattr(a, "resume_base_commit", None), args, code, meta.get("native"))
        if not path.is_file():
            raise SystemExit("refusing: candidates.jsonl is missing")
    else:
        progress = {"code_sha256": code, "plan": None, "prefixes": [[0, hashlib.sha256().hexdigest()]]}
    progress.update(version=1, args=args, native=meta.get("native"))
    with ctx.Pool(a.workers, initializer=_init, initargs=(a.judge_raster, a.judge_hidden)) as pool, \
            path.open("r+b" if resume else "w+b") as fh:
        if not resume:
            os.fsync(fh.fileno())
            _publish_json(progress_path, progress, dir_fd)
        plain_cap, probe = {}, {}
        for k, (_, budgets) in sorted(train.items()):
            for b in budgets:
                rows = evaluate_batch(pool, [(k, b, "plain", s) for s in range(a.plain_probe)])
                plain_cap[(k, b)] = len({r["hash"] for r in rows if r["ok"]})
                probe[(k, b, "plain")] = {r["seed"]: r for r in rows}  # reused by the plain stream (same rows)
        meta["plain_cap"] = {f"{k}/{b}": v for (k, b), v in plain_cap.items()}
        q = quotas(train, total, plain_cap)
        meta["quota"] = {"/".join(c): n for c, n in sorted(q.items())}
        bad = defaultdict(list)
        cells = [(c, 0, n, "train") for c, n in sorted(q.items())]
        cells += [((k, b, p), HELD_OFFSET, round(a.held / len(bs) * PRESET_SHARE[p]), "held_out")
                  for k, (_, bs) in sorted(held.items()) for b in bs for p in PRESET_SHARE]
        cells = [(c, off, n if role == "held_out" else int(n * a.over + 0.999), 5 * max(n, 1), role)
                 for c, off, n, role in cells]
        plan = {"cells": [["/".join(c), off, want, cap, role] for c, off, want, cap, role in cells],
                "quota": meta["quota"], "plain_cap": meta["plain_cap"]}
        if progress.get("plan") is not None and progress["plan"] != plan:
            raise SystemExit("refusing: candidate quota or cell list differs from progress record")
        kept, prefixes, digest = _recover_candidate_cells(fh, cells, progress.get("prefixes"))
        if resume:
            script_shas = {"start": progress["code_sha256"][BUILD_SCRIPT], "resume": code[BUILD_SCRIPT]}
            source = ({"base_commit": progress["base_commit"]} if "base_commit" in progress
                      else {"progress": progress_path.name})
            meta["resumed"] = {"cells_kept": len(kept), "partial_sha256": sha(path), **source,
                               "build_script_sha256": script_shas}
            progress["build_script_sha256"] = script_shas
            _invalidate_candidates(out)
        progress.update(plan=plan, prefixes=prefixes)
        _publish_json(progress_path, progress, dir_fd)
        fh.seek(prefixes[-1][0])
        fh.truncate()
        all_rows = []
        for i, (cell, off, want, cap, role) in enumerate(cells):
            if i < len(kept):
                rows = kept[i]
            else:
                rows, _ = stream(pool, cell, off, want, cap, print, cache=probe.get(cell), workers=a.workers)
                for r in rows:
                    r["role"] = role
                    line = (json.dumps(r, sort_keys=True) + "\n").encode()
                    fh.write(line)
                    digest.update(line)
                # Commit the progress record only after the JSONL prefix it describes is durable.
                fh.flush()
                os.fsync(fh.fileno())
                prefixes.append([fh.tell(), digest.hexdigest()])
                _publish_json(progress_path, progress, dir_fd)
                print(f"cells {i + 1}/{len(cells)} {time.time() - t0:.0f}s {'/'.join(cell)}", flush=True)
            got = sum(r["ok"] for r in rows)
            if got < want:
                meta["shortfall"]["/".join(cell)] = {"want": want, "got": got}
            for r in rows:
                all_rows.append(r)
                if not r["ok"] and r["reason"].startswith("gate:"):
                    fam = (train.get(r["kind"]) or held[r["kind"]])[0]
                    if sum(x["reason"] == r["reason"] for x in bad[fam]) < 16:
                        bad[fam].append(r)
        canaries = []
        meta["canaries"] = {}
        for fam in sorted({f for f, _ in train.values()}):
            ks = sorted(k for k, (f, _) in train.items() if f == fam)
            g, b = family_canaries(pool, ks, train, bad.get(fam, []))
            if a.judge_raster != "torch":  # ruling Q4: bad canary verdicts on both paths too
                again = evaluate_batch(pool, [canary_job(r, force=True) for r in b])
                for r, x in zip(b, again):
                    if {k: v for k, v in x.items() if k != "xcheck"} != {k: v for k, v in r.items() if k not in ("role", "xcheck")}:
                        raise RuntimeError(f"bad canary verdict differs on torch: {r}")
            canaries += [dict(r, canary="good") for r in g] + [dict(r, canary="bad") for r in b]
            synth_count = sum("corrupt" in r for r in b)
            meta["canaries"][fam] = {"good": len(g), "bad_natural": len(b) - synth_count,
                                    "bad_synthetic": synth_count, "reasons": dict(Counter(r["reason"] for r in b))}
    (out / "canaries.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in canaries))
    meta.update({key: sha(out / name) for name, key in CANDIDATE_FILES.items()})
    shell_rates, shell_flagged = _shell_filter_summary(all_rows)
    meta["shell_filter"] = shell_rates
    meta["shell_filter_flagged"] = shell_flagged
    meta["fields_sha256"] = sha(ROOT / "docs/m2/actions_v1_fields.yaml")
    meta["code_sha256"] = _code_shas()
    if meta["code_sha256"] != code:
        raise SystemExit("refusing: code sha256 changed during candidates build")
    if a.judge_raster != "torch":
        rows_x = Counter(json.loads(x).get("xcheck", "none") for x in (out / "candidates.jsonl").read_text().splitlines())
        meta["xcheck_counts"] = dict(sorted(rows_x.items()))
    meta["wall_s"] = time.time() - t0
    _publish_json(out / "candidates_meta.json", meta, dir_fd)
    print("candidates done", f"{meta['wall_s']:.0f}s", "shortfall cells:", len(meta["shortfall"]),
          "shell_flagged:", len(shell_flagged))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _code_shas():
    files = [p for package in CODE_PACKAGES for p in sorted((ROOT / "polyzero" / package).rglob("*.py"))]
    files += [
        ROOT / "docs/m2/kinds_v1.yaml",
        ROOT / "docs/m2/actions_v1_fields.yaml",
        ROOT / "polyzero/model/actions.py",
        ROOT / "polyzero/model/fields.py",
        ROOT / "polyzero/model/legality.py",
        ROOT / "polyzero/model/normal_form.py",
        ROOT / "polyzero/model/width_mask.py",
        ROOT / "polyzero/configs/default.yaml",
        ROOT / "polyzero/model/samples.py",
        ROOT / "polyzero/model/roles.py",
        ROOT / "polyzero/config.py",
        ROOT / "polyzero/native.py",
        ROOT / "polyzero/data/corrupt.py",
        ROOT / BUILD_SCRIPT,
        ROOT / "scripts/gen_contamination.py",
    ]
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def _verify_code_shas(meta):
    want_fields = meta.get("fields_sha256")
    got_fields = sha(ROOT / "docs/m2/actions_v1_fields.yaml")
    if not want_fields or want_fields != got_fields:
        raise SystemExit(f"refusing: codec table sha256 differs ({got_fields} != {want_fields})")
    want_code = meta.get("code_sha256")
    got_code = _code_shas()
    if not want_code or want_code != got_code:
        diff = sorted(k for k in set(want_code or {}) | set(got_code)
                      if (want_code or {}).get(k) != got_code.get(k))
        raise SystemExit(f"refusing: code sha256 differs for {diff[:5]}")


def _completed_candidates(out):
    try:
        meta = json.loads((out / "candidates_meta.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        raise SystemExit("refusing: missing or invalid candidate completion record") from None
    if not isinstance(meta, dict):
        raise SystemExit("refusing: invalid candidate completion record")
    _verify_code_shas(meta)
    for name, key in CANDIDATE_FILES.items():
        path = out / name
        if not path.is_file() or sha(path) != meta.get(key):
            raise SystemExit(f"refusing: {name} sha256 differs from candidate completion record")
    return meta


def _shell_filter_summary(rows):
    total, rej = Counter(), Counter()
    for r in rows:
        cell = f"{r['kind']}/{r['budget']}/{r['preset']}"
        total[cell] += 1
        if not r["ok"] and r.get("reason") == "shell_filter":
            rej[cell] += 1
    rates = {
        cell: {"rejected": rej[cell], "total": total[cell], "rate": rej[cell] / total[cell]}
        for cell in sorted(total)
    }
    flagged = [cell for cell, info in rates.items() if info["rate"] > SHELL_FLAG_RATE]
    return rates, flagged


def load_drops(files):
    drops = set()
    for f in files or []:
        for line in Path(f).read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                drops.add((d["kind"], d["budget"], d["preset"], int(d["seed"])))
    return drops


def load_candidates(out):
    """candidates.jsonl, then the top-up rows (ruling Q3) if any."""
    rows = [json.loads(x) for x in (out / "candidates.jsonl").read_text().splitlines()]
    if (out / "topup.jsonl").exists():
        rows += [json.loads(x) for x in (out / "topup.jsonl").read_text().splitlines()]
    return rows


def select(rows, q, drops, canaries):
    """The final set: (rows, taken per cell, excluded reasons per kind). Train cells take their first `q` surviving
    rows in seed order; rows past the quota never claim a hash, so extra stream rows change nothing (top-up = one
    long stream, tested)."""
    canary = {(r["kind"], r["budget"], r["preset"], r["seed"]) for r in canaries}
    # Good and synthetic bad canaries use the offset stream. Also exclude candidate hashes matching a canary's
    # good NF hash or bad raw hash (train and held out), regardless of seed.
    canary_hash = {r["hash"] for r in canaries if r.get("hash")} | {r["raw_hash"] for r in canaries if r.get("raw_hash")}
    rows = sorted(rows, key=lambda r: (r["kind"], r["budget"], r["preset"], r["seed"]))
    taken, hashes, out_rows = Counter(), set(), []
    reasons = defaultdict(Counter)
    for r in rows:
        key = (r["kind"], r["budget"], r["preset"], r["seed"])
        if not r["ok"]:
            reasons[r["kind"]][r["reason"].split(":")[0] if r["reason"].startswith("error") else r["reason"]] += 1
            continue
        if key in drops:
            reasons[r["kind"]]["contamination"] += 1
            continue
        if key in canary:
            continue
        if r["hash"] in canary_hash:
            reasons[r["kind"]]["canary_hash"] += 1
            continue
        cell = key[:3]
        n = q.get(cell) if r["role"] == "train" else None
        if n is not None and taken[cell] >= n:
            continue
        if r["hash"] in hashes:
            reasons[r["kind"]]["duplicate_across_cells"] += 1
            continue
        hashes.add(r["hash"])
        taken[cell] += 1
        split = split_of(r["seed"]) if r["role"] == "train" else "held_out"
        out_rows.append({"kind": r["kind"], "budget": r["budget"], "preset": r["preset"], "seed": r["seed"],
                         "split": split, "hash": r["hash"], "nf_repairs": r.get("nf_repairs", 0)})
    return out_rows, taken, reasons


def topup_rows(pool, rows, q, drops, canaries, workers=4):
    """The new top-up rows for candidate rows `rows` (see topup)."""
    new = []
    for _ in range(100):  # rounds: an earlier cell's new rows can take a later cell's hash
        _, taken, _ = select(rows + new, q, drops, canaries)
        moved = False
        for cell, n in sorted(q.items()):
            if taken[cell] >= n:
                continue
            mine = [r for r in rows + new if r["role"] == "train" and (r["kind"], r["budget"], r["preset"]) == cell]
            nxt = max((r["seed"] for r in mine), default=-1) + 1
            cap = 5 * max(n, 1) - nxt
            if cap <= 0:
                continue
            got, _ = stream(pool, cell, nxt, n - taken[cell], cap, print, workers=workers,
                            seen={r["hash"] for r in mine if r["ok"]})
            for r in got:
                r["role"] = "train"
            new += got
            moved = moved or bool(got)
            print(f"topup {'/'.join(cell)} need {n - taken[cell]} rows {len(got)}", flush=True)
        if not moved:
            return new
    raise RuntimeError("top-up did not settle in 100 rounds")


def topup(a):
    """Ruling Q3 (pre-registered fallback): only train cells short after contamination + canary exclusion continue
    the same seed stream (from the cell's next seed, within the same 5 x quota cap, carrying the cell's hashes).
    Rows go to topup.jsonl, the ok ones also to topup_programs.jsonl: contamination runs on those only, then `final`
    with every drop file. Repeatable: a second call continues after the first's rows."""
    out = Path(a.out)
    meta = _completed_candidates(out)
    q = {tuple(k.split("/")): n for k, n in meta["quota"].items()}
    canaries = [json.loads(x) for x in (out / "canaries.jsonl").read_text().splitlines()]
    drops = load_drops(a.drop)
    rows = load_candidates(out)
    old = (out / "topup.jsonl").read_text().splitlines() if (out / "topup.jsonl").exists() else []
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.judge_raster,)) as pool:
        new = topup_rows(pool, rows, q, drops, canaries, a.workers)
    (out / "topup.jsonl").write_text("".join(x + "\n" for x in old) + "".join(json.dumps(r, sort_keys=True) + "\n" for r in new))
    (out / "topup_programs.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in new if r["ok"]))
    _, taken, _ = select(rows + new, q, drops, canaries)
    left = {"/".join(c): {"quota": n, "got": taken[c]} for c, n in sorted(q.items()) if taken[c] < n}
    print("topup rows", len(new), "ok", sum(r["ok"] for r in new), "cells still short", len(left))


def final(a):
    out = Path(a.out)
    meta = _completed_candidates(out)
    drops = load_drops(a.drop)
    q = {tuple(k.split("/")): n for k, n in meta["quota"].items()}
    rows = load_candidates(out)
    canaries = [json.loads(x) for x in (out / "canaries.jsonl").read_text().splitlines()]
    out_rows, taken, reasons = select(rows, q, drops, canaries)
    short = {"/".join(c): {"quota": n, "got": taken[c]} for c, n in sorted(q.items()) if taken[c] < n}
    (out / "programs.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in out_rows))
    counts = defaultdict(Counter)
    for r in out_rows:
        counts[r["kind"]][r["split"]] += 1
    shell_rates, shell_flagged = _shell_filter_summary(rows)
    manifest = {
        "dataset": "v0", "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "splits": {n: [rr.start, rr.stop] for n, rr in SPLITS}, "programs": len(out_rows),
        "programs_sha256": sha(out / "programs.jsonl"), "canaries_sha256": sha(out / "canaries.jsonl"),
        "candidates_sha256": sha(out / "candidates.jsonl"),
        "topup_sha256": sha(out / "topup.jsonl") if (out / "topup.jsonl").exists() else None,
        "judge_raster": meta.get("judge_raster", "torch"), "judge_hidden": meta.get("judge_hidden", "numpy"),
        "native": meta.get("native"),
        "xcheck_counts": meta.get("xcheck_counts"),
        "drop_files_sha256": {Path(f).name: sha(f) for f in a.drop or []},
        "fields_sha256": sha(ROOT / "docs/m2/actions_v1_fields.yaml"),
        "code_sha256": _code_shas(),
        "per_kind": {k: dict(c) for k, c in sorted(counts.items())},
        "excluded_per_kind": {k: dict(c) for k, c in sorted(reasons.items())},
        "shell_filter": shell_rates,
        "shell_filter_flagged": shell_flagged,
        "nf_repairs_per_kind": {k: sum(r["nf_repairs"] for r in out_rows if r["kind"] == k) for k in sorted(counts)},
        "shortfall": short, "candidate_shortfall": meta["shortfall"], "plain_cap": meta["plain_cap"],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    print("programs", len(out_rows), "shortfall cells", len(short), "manifest", sha(out / "manifest.json"))


STAGES = {"candidates": candidates, "topup": topup, "final": final}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("--out", default="out/dataset_v0")
    ap.add_argument("--train", type=int, default=80000)
    ap.add_argument("--held", type=int, default=1000)
    ap.add_argument("--over", type=float, default=1.3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--judge-raster", choices=["torch", "native"], default="torch",
                    help="candidates only (D52 9(i) exception): native raster with the torch cross-check rule")
    ap.add_argument("--judge-hidden", choices=["numpy", "native"], default="numpy",
                    help="candidates only (D57): native hidden geometry with the NumPy cross-check rule")
    ap.add_argument("--drop", action="append")
    ap.add_argument("--plain-probe", type=int, default=200)
    ap.add_argument("--kinds", nargs="+", help="test runs only (with --allow-missing): these train kinds only")
    ap.add_argument("--allow-missing", action="store_true", help="test runs only: kinds not yet written are skipped")
    ap.add_argument("--resume", action="store_true", help="candidates only: continue an interrupted build in --out")
    ap.add_argument("--resume-base-commit", metavar="SHA",
                    help="with --resume and no progress record: original commit (reuse the original arguments)")
    a = ap.parse_args(argv)
    if a.resume and a.stage != "candidates":
        ap.error("--resume is only allowed for candidates")
    if a.resume_base_commit and not a.resume:
        ap.error("--resume-base-commit requires --resume")
    if a.judge_hidden == "native":
        if a.stage != "candidates":
            ap.error("--judge-hidden native is only allowed for candidates")
        if a.judge_raster != "native":
            ap.error("--judge-hidden native requires --judge-raster native")
    if a.workers > 8:  # advisor ruling Q2 (15 Dec): 8 only with no writer and no timing run; 4 with one writer
        sys.exit("at most 8 workers")
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("PYTHONHASHSEED=0 required")
    from polyzero.model import inputs
    try:
        inputs.refuse_held_out(a.out, *(a.drop or []))
    except ValueError as e:
        raise SystemExit(str(e)) from None
    STAGES[a.stage](a)


if __name__ == "__main__":
    main()
