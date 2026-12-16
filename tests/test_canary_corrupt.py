"""Synthetic dataset canaries exercise the same gate path as candidates."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_dataset_v0 as B  # noqa: E402
import canary_check  # noqa: E402
from polyzero import ir, native  # noqa: E402
from polyzero.data.corrupt import CORRUPTIONS, NotApplicable  # noqa: E402
from polyzero.gen import generate, registry  # noqa: E402
from polyzero.judge import checks  # noqa: E402
from polyzero.kernel import build  # noqa: E402


TARGETS = {
    "float_part": "floating_part",
    "duplicate_part": "duplicate_surface",
    "lift_model": "not_grounded",
    "oversize_model": "size_out_of_bounds",
}
PILOTS = {
    "buildings_structures": "fence_section",
    "medieval_fantasy": "treasure_chest",
    "nature": "pine_tree",
    "scifi_vehicles": "rocket",
}
REGISTERED_FAMILIES = {family for kind, (family, _) in B.kinds_v1()[0].items() if kind in registry()}


@pytest.fixture(scope="module")
def cfg():
    B._init("torch")
    return B._CFG


@pytest.mark.parametrize("family", sorted(REGISTERED_FAMILIES))
@pytest.mark.parametrize("seed", [B.CANARY_OFFSET, B.CANARY_OFFSET + 1])
def test_corruptions_build_and_fail_the_target_gate(cfg, family, seed):
    job = (PILOTS[family], "tiny", "varied", seed)
    original = generate(*job, cfg)
    before = ir.to_dict(original)
    assert B.evaluate(job)["ok"]
    assert set(CORRUPTIONS) == set(TARGETS)
    for name, corrupt in CORRUPTIONS.items():
        first = corrupt(original, cfg)
        assert first is not original
        assert TARGETS[name] in {f.code for f in checks.check(build(first, cfg), first, cfg)}
        assert ir.canonical_hash(first, cfg) == ir.canonical_hash(corrupt(original, cfg), cfg)
        row = B.evaluate(job + (False, name))
        assert row["corrupt"] == name
        assert not row["ok"] and row["reason"].startswith("gate:")
        assert TARGETS[name] in row["reason"].removeprefix("gate:").split(",")
        assert row["raw_hash"] == ir.canonical_hash(first, cfg)
        assert ir.to_dict(original) == before


def test_float_part_not_applicable_without_a_second_part(cfg):
    program = ir.Program("box", 1, ["#FFFFFF"], "tiny", [
        ir.Part("base", [ir.Op("prim", {"type": "box", "size": [1, 1, 1]})]),
    ])
    with pytest.raises(NotApplicable):
        CORRUPTIONS["float_part"](program, cfg)


def _synthetic_rows():
    return [{"kind": "rocket", "ok": False, "raw_hash": f"{name}-{i}", "corrupt": name,
             "reason": f"gate:{TARGETS[name]}"}
            for i in range(8) for name in CORRUPTIONS]


@pytest.mark.parametrize("natural_count", [0, 40])
def test_bad_canaries_round_robin_and_natural_cap(natural_count):
    synthetic = _synthetic_rows()
    natural = [{"kind": "rocket", "ok": False, "raw_hash": f"n{i}", "reason": f"gate:{'ab'[i % 2]}"}
               for i in range(natural_count)]
    if natural:
        natural[0]["raw_hash"] = synthetic[0]["raw_hash"]  # natural wins the shared hash
    ignored = dict(synthetic[0], reason="error:KernelError")
    rows = B.bad_canaries(natural, [ignored, *synthetic, *synthetic])
    n = min(natural_count, 8)
    assert len(rows) == len({r["raw_hash"] for r in rows}) == 16
    assert len({r["reason"] for r in rows}) >= 4
    assert rows[:n] == natural[:n]
    assert [r["corrupt"] for r in rows[n:]] == list(CORRUPTIONS) * ((16 - n) // len(CORRUPTIONS))
    assert ignored not in rows


@pytest.mark.parametrize("enough_rows", [False, True])
def test_bad_canaries_requires_count_and_reasons(enough_rows):
    synthetic = _synthetic_rows()
    if enough_rows:
        synthetic = [dict(r, reason="gate:floating_part") for r in synthetic]
        message = "scifi_vehicles: 16/16 bad canaries, 1/4 distinct gate reasons"
    else:
        synthetic = synthetic[:12]
        message = "scifi_vehicles: 12/16 bad canaries, 4/4 distinct gate reasons"
    with pytest.raises(RuntimeError, match=message):
        B.bad_canaries([], synthetic)


class _InlinePool:
    def __init__(self, _workers, initializer, initargs):
        initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        pass

    def map(self, fn, jobs, chunksize=1):
        return [fn(job) for job in jobs]

    def imap_unordered(self, fn, jobs, chunksize=1):
        return reversed([fn(job) for job in jobs])  # any order: the caller must sort the rows itself


def test_replay_synthetic_canaries(cfg, tmp_path, monkeypatch):
    job = ("rocket", "tiny", "varied", B.CANARY_OFFSET)
    good = dict(B.evaluate(job), canary="good")
    original = generate(*job, cfg)
    path = tmp_path / "canaries.jsonl"

    def freeze_bad(name):
        program = CORRUPTIONS[name](original, cfg)
        codes = sorted({f.code for f in checks.check(build(program, cfg), program, cfg)})
        assert TARGETS[name] in codes
        return dict(zip(("kind", "budget", "preset", "seed"), job), ok=False, canary="bad", corrupt=name,
                    reason="gate:" + ",".join(codes), raw_hash=ir.canonical_hash(program, cfg))

    def replay(rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return canary_check.check(path, B.sha(path), workers=1)

    lift, floating = freeze_bad("lift_model"), freeze_bad("float_part")
    assert replay([good, lift, floating])["ok"]
    stripped = {k: v for k, v in lift.items() if k != "corrupt"}
    result = replay([good, stripped, floating])
    assert not result["ok"] and len(result["misses"]) == 1
    assert result["misses"][0]["have"]["ok"]

    real_check = checks.check

    def skip_grounding(*args, **kwargs):
        return [f for f in real_check(*args, **kwargs) if f.code != "not_grounded"]

    # Run in-process so the deliberately weakened gate is visible to the worker.
    monkeypatch.setattr(canary_check.mp, "get_context", lambda _: SimpleNamespace(Pool=_InlinePool))
    monkeypatch.setattr(checks, "check", skip_grounding)
    result = replay([good, lift, floating])
    assert not result["ok"] and len(result["misses"]) == 1
    assert result["misses"][0]["want"]["reason"] == "gate:not_grounded"


def test_candidates_summarizes_and_rechecks_synthetic_canaries(tmp_path, monkeypatch):
    train = {"rocket": ("scifi_vehicles", ["tiny"])}
    synthetic_jobs = []

    def evaluate(job):
        row = dict(zip(("kind", "budget", "preset", "seed"), job[:4]))
        if len(job) == 6:
            synthetic_jobs.append(job)
            name = job[5]
            return dict(row, ok=False, corrupt=name, reason=f"gate:{TARGETS[name]}",
                        raw_hash=f"{job[3]}/{name}", xcheck="canary")
        return dict(row, ok=True, hash=str(job))

    monkeypatch.setattr(B, "kinds_v1", lambda: (train, {}))
    monkeypatch.setattr(B, "evaluate", evaluate)
    monkeypatch.setattr(B, "_init", lambda *_: None)
    monkeypatch.setattr(B.mp, "get_context", lambda _: SimpleNamespace(Pool=_InlinePool))
    monkeypatch.setattr(native, "lib", lambda: object())
    monkeypatch.setattr(native, "provenance", lambda: {})
    B.candidates(SimpleNamespace(out=tmp_path, train=100, held=0, over=1, plain_probe=1,
                                 allow_missing=False, kinds=None, judge_raster="native", judge_hidden="numpy",
                                 workers=1))
    meta = json.loads((tmp_path / "candidates_meta.json").read_text())
    path = tmp_path / "canaries.jsonl"
    frozen = [json.loads(line) for line in path.read_text().splitlines()]
    assert meta["canaries_sha256"] == B.sha(path)
    assert meta["canaries"] == {"scifi_vehicles": {
        "good": 16, "bad_natural": 0, "bad_synthetic": 16,
        "reasons": {f"gate:{code}": 4 for code in TARGETS.values()},
    }}
    assert len([j for j in synthetic_jobs if not j[4]]) == 32 * len(CORRUPTIONS)
    assert [j for j in synthetic_jobs if j[4]] == [B.canary_job(r, force=True) for r in frozen if r["canary"] == "bad"]
