"""D60 orchestration tests with synthetic programs and subprocess stubs."""
import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import dataset_v0_sealed as driver

COMMIT = "1" * 40
FAMILIES = {
    "buildings_structures": "building",
    "medieval_fantasy": "medieval",
    "nature": "tree",
    "scifi_vehicles": "vehicle",
}
RELEASE_KEYS = set("""
    dataset built pythonhashseed splits programs programs_sha256 canaries_sha256
    candidates_sha256 topup_sha256 judge_raster judge_hidden native xcheck_counts
    drop_files_sha256 fields_sha256 code_sha256 per_kind nf_repairs_per_kind shortfall
    candidate_shortfall plain_cap excluded_per_family shell_filter_per_family
    seen_contamination_per_kind sealed_manifest_sha256 sealed_files_sha256 pre_held_state_sha256
    driver_sha256 contamination_code_sha256 pinned_commit contamination_passes
    contamination_loop_stop contamination_max_passes seen_drop_total held_drop_total
""".split())
SAFE_LINE = re.compile(
    r"(?:stage S[0-7] (?:start|done \d+s)|heartbeat S[0-7] \d+s|"
    r"generator family (?:buildings_structures|medieval_fantasy|nature|scifi_vehicles) checked \d+ dropped \d+|"
    r"pass \d+ new_rows \d+ new_ok \d+ seen_drops \d+ held_drops \d+|"
    r"loop stop (?:converged|max_passes)|"
    r"held kinds over 10%: \d+|check I[1-7] (?:PASS|FAIL)|final programs \d+ short_cells \d+|"
    r"sha256 (?:release/(?:programs.jsonl|canaries.jsonl|manifest.json)|sealed/work/manifest.json) [0-9a-f]{64}|"
    r"FAILED at S[0-7]: [A-Za-z][A-Za-z0-9_]*)"
)

STUB_COMMON = """\
import argparse
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

mode = os.getenv("STUB_MODE", "")

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def write(path, data):
    path.write_text("".join(json.dumps(row) + "\\n" for row in data))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def key(row):
    return tuple(row[f] for f in ("kind", "budget", "preset", "seed"))
"""
STUB_CONTAMINATION = STUB_COMMON + """
parser = argparse.ArgumentParser()
parser.add_argument("--refs")
parser.add_argument("--folders", nargs="+")
parser.add_argument("--programs", type=Path)
parser.add_argument("--workers")
for flag in ("drop", "sealed", "out"):
    parser.add_argument("--" + flag, type=Path)
a = parser.parse_args()
assert Path.cwd() == Path(os.environ["STUB_M2"])
programs = rows(a.programs)
assert programs, "contamination received zero rows"
print("private contamination output: building/seed/12")
if a.refs == "held":
    assert len(a.folders) == 2
    if mode == "slow" and a.programs.name == "ids_1.jsonl":
        time.sleep(0.15)
    if mode == "skip_held":
        programs.pop()
    dropped = [r for r in programs if mode != "zero" and r["kind"] == "building" and r["seed"] in (1, 5)]
    checked, counts = Counter(r["kind"] for r in programs), Counter(r["kind"] for r in dropped)
    write(a.drop, dropped)
    a.sealed.write_text(json.dumps({"per_kind": {
        k: {"checked": n, "dropped": counts[k]} for k, n in checked.items()
    }}))
else:
    if mode == "skip_seen":
        programs.pop()
    a.out.write_text(json.dumps({"rows": [dict(r, drop="iou" if mode == "cycle" or
        r["seed"] == 3 else None) for r in programs]}))
"""
STUB_BUILD = STUB_COMMON + """
parser = argparse.ArgumentParser()
parser.add_argument("stage")
parser.add_argument("--out", type=Path)
parser.add_argument("--judge-raster")
parser.add_argument("--workers")
parser.add_argument("--drop", type=Path, action="append")
a = parser.parse_args()
assert Path.cwd() == Path(os.environ["STUB_PINNED"])
out = a.out
candidates, topup = rows(out / "candidates.jsonl"), rows(out / "topup.jsonl")
canaries = rows(out / "canaries.jsonl")
drops = {key(row) for path in a.drop for row in rows(path)}
assert "seen_drop.jsonl" in {p.name for p in a.drop}
assert "sealed_held_drop_1.jsonl" in {p.name for p in a.drop}
if a.stage == "topup":
    print("topup building/tiny/varied need 1 rows 2", flush=True)
    if mode == "error":
        raise RuntimeError("private RasterMismatch building/tiny/varied/12")
    assert a.judge_raster == "native" and a.workers == "1"
    start = max(row["seed"] for row in topup) + 1
    new = []
    if mode in ("zero", "cap"):
        end = 10 if mode == "cap" else start + 1
        new = [dict(topup[0], seed=seed, ok=False, reason="shell_filter") for seed in range(start, end)]
        for row in new:
            del row["hash"]
    elif mode == "cycle" or start <= 7:
        if start >= 5 and mode != "cycle":
            assert ("building", "tiny", "varied", 3) in drops
        if start >= 7 and mode != "cycle":
            assert ("building", "tiny", "varied", 5) in drops
        new = [dict(topup[0], seed=s, hash=f"b{s}") for s in range(start, start + 2)]
    write(out / "topup.jsonl", topup + new)
    write(out / "topup_programs.jsonl", [row for row in new if row["ok"]][1 if mode == "skip_batch" else 0:])
    raise SystemExit(0)

if out.name == "i4_shadow":
    print("private shadow output: building/tiny/varied", flush=True)
    time.sleep(0.08)
eligible = [row for row in candidates + topup if row["ok"] and key(row) not in drops]
quotas = json.loads((out / "candidates_meta.json").read_text())["quota"]
train, taken = [], Counter()
for row in eligible:
    if row["role"] == "train":
        cell = "/".join(key(row)[:3])
        if taken[cell] < quotas[cell]:
            train.append(row)
            taken[cell] += 1
held = [row for row in eligible if row["role"] == "held_out"]
selected = train + held
if mode == "select_drop":
    selected[0] = candidates[0]
if mode == "select_canary":
    selected[0] = dict(canaries[0], hash="different")
if mode == "select_hash":
    selected[0] = dict(selected[0], hash=canaries[0]["raw_hash"])
if mode == "unchecked":
    write(out / "topup.jsonl", topup + [dict(topup[0], seed=topup[-1]["seed"] + 1)])
if mode == "gap":
    write(out / "topup.jsonl", topup + [dict(topup[0], seed=50, ok=False)])
if mode == "repeat":
    write(out / "topup.jsonl", topup + [dict(topup[0], ok=False)])
if mode == "change_state":
    Path(os.environ["STUB_PUBLIC"], "topup.jsonl").write_text("")
selected = [{**{k: r[k] for k in ("kind", "budget", "preset", "seed", "hash")},
             "split": "train" if r["role"] == "train" else "held_out",
             "nf_repairs": 0} for r in selected]
write(out / "programs.jsonl", selected)
counts = defaultdict(Counter)
for row in selected:
    counts[row["kind"]][row["split"]] += 1
manifest = dict(dataset="v0", built="fixed", pythonhashseed="0", splits={}, programs=len(selected),
    programs_sha256=sha(out / "programs.jsonl"), canaries_sha256=sha(out / "canaries.jsonl"),
    candidates_sha256=sha(out / "candidates.jsonl"), topup_sha256=sha(out / "topup.jsonl"),
    judge_raster="native", judge_hidden="numpy", native=None, xcheck_counts={},
    drop_files_sha256={p.name: sha(p) for p in a.drop}, fields_sha256="", code_sha256={},
    per_kind=counts, nf_repairs_per_kind={}, candidate_shortfall={}, plain_cap={},
    shortfall={cell: {"quota": quota, "got": taken[cell]} for cell, quota in quotas.items() if taken[cell] < quota},
    excluded_per_kind={"building": {"contamination": len(drops)}},
    shell_filter={"building/tiny/varied": {"rejected": 0, "total": len(candidates) + len(topup), "rate": 0.},
                  "building/tiny/plain": {"rejected": 1, "total": 2, "rate": 0.5}},
    shell_filter_flagged=["building/tiny/plain"])
if mode == "unsafe_manifest":
    manifest["private_counts"] = {"building": 12}
if mode == "bad_manifest":
    manifest["programs"] += 1
(out / "manifest.json").write_text(json.dumps(manifest))
"""


def fixture_row(kind, seed, role="train"):
    return {"kind": kind, "budget": "tiny", "preset": "varied", "seed": seed,
            "role": role, "ok": True, "hash": f"{kind}{seed}"}


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def case(tmp_path, monkeypatch, request):
    root, pinned, public, seen, sealed, bin_dir = (
        tmp_path / name for name in ("m2", "pinned", "public", "seen", "private", "bin")
    )
    for directory in (root / "scripts", pinned / "scripts", pinned / "docs/m2", public, seen, bin_dir):
        directory.mkdir(parents=True)
    folders = [tmp_path / name for name in ("fixture-a", "fixture-b")]
    for folder in folders:
        folder.mkdir()
    contam = root / "scripts/gen_contamination.py"
    contam.write_text(STUB_CONTAMINATION)
    (pinned / "scripts/build_dataset_v0.py").write_text(STUB_BUILD)
    (pinned / "docs/m2/kinds_v1.yaml").write_text(json.dumps({
        "families": {family: {"train": [{"name": kind}], "held_out": []}
                     for family, kind in FAMILIES.items()}
    }))
    git = bin_dir / "git"
    git.write_text(f"#!{sys.executable}\nimport os, sys\n"
                   "assert sys.argv[3] == os.environ['STUB_PINNED']\n"
                   f"print(os.getenv('STUB_COMMIT', '{COMMIT}') if sys.argv[4] == 'rev-parse' "
                   "else os.getenv('STUB_DIRTY', ''))\n")
    git.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("STUB_M2", str(root))
    monkeypatch.setenv("STUB_PINNED", str(pinned))
    monkeypatch.setenv("STUB_PUBLIC", str(public))
    monkeypatch.setattr(driver, "ROOT", root)
    monkeypatch.setattr(sys, "path", sys.path.copy())

    candidates = ([fixture_row("building", seed) for seed in range(2)] +
                  [fixture_row(kind, 1_000_000, "held_out") for kind in ("medieval", "tree", "vehicle")])
    quota = {"building/tiny/varied": 2}
    extra_stream_rows = getattr(request, "param", 0)
    if extra_stream_rows:
        candidates.append(dict(fixture_row("tree", 0), preset="plain"))
        candidates.extend({"kind": "tree", "budget": "tiny", "preset": "plain", "seed": seed,
                           "role": "train", "ok": False, "reason": "shell_filter"}
                          for seed in range(1, extra_stream_rows))
        quota["tree/tiny/plain"] = 2
    write_rows(public / "candidates.jsonl", candidates)
    (public / "candidates_meta.json").write_text(json.dumps({"quota": quota}))
    write_rows(public / "topup.jsonl", [fixture_row("building", 2)])
    write_rows(public / "canaries.jsonl", [dict(fixture_row("building", 2_000_000), raw_hash="canary_raw")])
    write_rows(seen / "seen_drop.jsonl", [fixture_row("building", 0)])
    state = tmp_path / "state.json"
    inputs = {f"out/dataset_v0/{path.name}": sha(path) for path in public.iterdir()}
    inputs["out/contam_v0/seen_drop.jsonl"] = sha(seen / "seen_drop.jsonl")
    state.write_text(json.dumps({
        "pinned_commit": COMMIT, "pinned_worktree": str(pinned), "seen_drop_files": 1,
        "ok_ids": sum(row["ok"] for row in candidates) + 1,
        "contamination_code": {"sha256": sha(contam), "path": "scripts/gen_contamination.py", "commit": COMMIT},
        "sha256": inputs,
    }))
    release = public / "final"
    args = ["--pinned", pinned, "--public", public, "--seen-drops", seen, "--state", state,
            "--folders", *folders, "--sealed-dir", sealed, "--release", release,
            "--contam-workers", "1", "--topup-workers", "1"]
    return SimpleNamespace(args=list(map(str, args)), public=public, inputs=inputs, seen=seen,
                           sealed=sealed, release=release, state=state, contam=contam)


def output(capsys):
    stdout, stderr = capsys.readouterr()
    assert stderr == ""
    lines = stdout.splitlines()
    assert all(SAFE_LINE.fullmatch(line) for line in lines), lines
    return lines


def test_sealed_converges_and_only_prints_allowlisted_lines(case, capsys):
    assert driver.main(case.args) == 0
    lines = output(capsys)
    passes = [line for line in lines if line.startswith("pass ")]
    assert passes == [
        "pass 1 new_rows 2 new_ok 2 seen_drops 1 held_drops 0",
        "pass 2 new_rows 2 new_ok 2 seen_drops 0 held_drops 1",
        "pass 3 new_rows 2 new_ok 2 seen_drops 0 held_drops 0",
    ]
    assert lines[lines.index(passes[-1]) + 1] == "loop stop converged"
    assert "generator family buildings_structures checked 3 dropped 1" in lines
    assert len([line for line in lines if line.startswith("generator family")]) == 4
    assert "held kinds over 10%: 1" in lines
    assert {f"check I{i} PASS" for i in range(1, 8)} <= set(lines)
    assert "final programs 5 short_cells 0" in lines
    assert "topup building/tiny/varied" in (case.sealed / "logs/topup_1.log").read_text()
    assert "private contamination output" in (case.sealed / "logs/held_1.log").read_text()
    for path in (*case.public.glob("*.json*"), *case.seen.glob("*.jsonl")):
        assert sha(path) == case.inputs[f"out/{'dataset_v0' if path.parent == case.public else 'contam_v0'}/{path.name}"]


def test_sealed_release_manifest_allowlist_and_digests(case, capsys):
    assert driver.main(case.args) == 0
    manifest = json.loads((case.release / "manifest.json").read_text())
    assert manifest.keys() == RELEASE_KEYS
    assert manifest["sealed_manifest_sha256"] == sha(case.sealed / "work/manifest.json")
    assert manifest["sealed_files_sha256"] == {
        str(path.relative_to(case.sealed)): sha(path) for path in case.sealed.rglob("*") if path.is_file()
    }
    assert manifest["excluded_per_family"] == {"buildings_structures": {"contamination": 4}}
    count = 2 + 5 + 7
    assert manifest["shell_filter_per_family"] == {
        "buildings_structures": {"rejected": 1, "total": count, "rate": 1 / count}}
    assert manifest["seen_contamination_per_kind"] == {"building": 1}
    assert (manifest["seen_drop_total"], manifest["held_drop_total"], manifest["contamination_passes"]) == (2, 2, 3)
    assert manifest["contamination_loop_stop"] == "converged"
    assert manifest["contamination_max_passes"] == 40
    assert manifest["pinned_commit"] == COMMIT
    assert manifest["pre_held_state_sha256"] == sha(case.state)
    assert manifest["driver_sha256"] == sha(Path(driver.__file__))
    assert manifest["contamination_code_sha256"] == sha(case.contam)
    lines = output(capsys)
    for path in case.release.iterdir():
        assert f"sha256 release/{path.name} {sha(path)}" in lines
    assert f"sha256 sealed/work/manifest.json {manifest['sealed_manifest_sha256']}" in lines


@pytest.mark.parametrize("fault", ["dataset", "seen", "extra_seen", "commit", "dirty", "contam", "sealed", "release"])
def test_sealed_S0_refuses_changed_or_existing_inputs(case, capsys, monkeypatch, fault):
    if fault == "dataset":
        (case.public / "topup.jsonl").write_text("")
    elif fault == "seen":
        (case.seen / "seen_drop.jsonl").write_text("")
    elif fault == "extra_seen":
        (case.seen / "seen_drop_extra.jsonl").touch()
    elif fault == "commit":
        monkeypatch.setenv("STUB_COMMIT", "2" * 40)
    elif fault == "dirty":
        monkeypatch.setenv("STUB_DIRTY", "?? example.py")
    elif fault == "contam":
        case.contam.write_text("")
    else:
        directory = getattr(case, fault)
        directory.mkdir()
        (directory / "keep-me").touch()
    assert driver.main(case.args) == 2
    assert output(capsys) == ["stage S0 start", "FAILED at S0: ValueError"]
    assert not (case.sealed / "work").exists()
    if fault in ("sealed", "release"):
        assert (getattr(case, fault) / "keep-me").is_file()


def test_sealed_restart_replaces_both_output_directories(case, capsys):
    assert driver.main(case.args) == 0
    output(capsys)
    manifest = (case.release / "manifest.json").read_bytes()
    for directory in (case.sealed, case.release):
        (directory / "junk").write_text("must not appear in the rerun")
    assert driver.main([*case.args, "--restart"]) == 0
    output(capsys)
    assert all(not (directory / "junk").exists() for directory in (case.sealed, case.release))
    assert (case.release / "manifest.json").read_bytes() == manifest


def test_sealed_checks_copied_input_sha(case, capsys, monkeypatch):
    copy = driver.shutil.copyfile

    def corrupt(source, dest):
        result = copy(source, dest)
        if dest.name == "candidates.jsonl":
            dest.write_text("")
        return result

    monkeypatch.setattr(driver.shutil, "copyfile", corrupt)
    assert driver.main(case.args) == 2
    assert output(capsys)[-1] == "FAILED at S1: ValueError"
    assert not case.release.exists()


@pytest.mark.parametrize(("mode", "check"), [
    ("skip_seen", "I1"), ("skip_held", "I1"), ("skip_batch", "I1"), ("unchecked", "I1"),
    ("select_drop", "I2"), ("select_canary", "I2"), ("select_hash", "I2"),
    ("gap", "I3"), ("repeat", "I3"),
    ("unsafe_manifest", "I6"), ("bad_manifest", "I6"), ("change_state", "I7"),
])
def test_sealed_failed_checks_prevent_release(case, capsys, monkeypatch, mode, check):
    monkeypatch.setenv("STUB_MODE", mode)
    assert driver.main(case.args) == 2
    lines = output(capsys)
    assert f"check {check} FAIL" in lines
    if mode.startswith("skip_"):
        stage = "S3" if mode == "skip_held" else "S4"
        assert lines[-1] == f"FAILED at {stage}: CheckFailed"
        assert not (case.sealed / "logs/final.log").exists()
    assert lines[-1].startswith("FAILED at ")
    assert not case.release.exists()


@pytest.mark.parametrize("case", [pytest.param(10, id="capped_cell")], indirect=True)
def test_sealed_releases_after_max_passes(case, capsys, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "cycle")
    monkeypatch.setattr(driver, "HEARTBEAT_SECONDS", 0.03)
    assert driver.main([*case.args, "--max-passes", "3"]) == 0
    lines = output(capsys)
    passes = [line for line in lines if line.startswith("pass ")]
    assert len(passes) == 3
    assert passes[-1] == "pass 3 new_rows 2 new_ok 2 seen_drops 2 held_drops 0"
    assert lines[lines.index(passes[-1]) + 1] == "loop stop max_passes"
    assert {f"check I{i} PASS" for i in range(1, 8)} <= set(lines)
    assert not any(line.startswith("heartbeat S6 ") for line in lines)
    assert "private shadow output" in (case.sealed / "logs/i4_shadow.log").read_text()
    manifest = json.loads((case.release / "manifest.json").read_text())
    assert manifest["contamination_passes"] == manifest["contamination_max_passes"] == 3
    assert manifest["contamination_loop_stop"] == "max_passes"
    assert manifest["shortfall"] == {
        "building/tiny/varied": {"quota": 2, "got": 1},
        "tree/tiny/plain": {"quota": 2, "got": 1},
    }
    stop = json.loads((case.sealed / "loop_stop.json").read_text())
    assert stop["shortfall_reasons"] == {"building/tiny/varied": "loop_max", "tree/tiny/plain": "cap"}

    shadow = case.sealed / "i4_shadow"
    for name in driver.DATASET_FILES:
        assert sha(shadow / name) == sha(case.sealed / "work" / name)
    shadow_manifest = json.loads((shadow / "manifest.json").read_text())
    assert shadow_manifest["shortfall"] == {"tree/tiny/plain": {"quota": 2, "got": 1}}
    expected_drops = set(manifest["drop_files_sha256"]) - {"sealed_seen_drop_3.jsonl", "sealed_held_drop_4.jsonl"}
    assert shadow_manifest["drop_files_sha256"] == {
        name: manifest["drop_files_sha256"][name] for name in expected_drops
    }
    assert {"loop_stop.json", "i4_shadow/manifest.json"} <= manifest["sealed_files_sha256"].keys()


@pytest.mark.parametrize("case", [pytest.param(1, id="short_cell")], indirect=True)
def test_sealed_max_passes_rejects_pre_cap_shadow_shortfall(case, capsys, monkeypatch):
    # Only the building cell has last-pass drops. The top-up stub leaves tree short.
    monkeypatch.setenv("STUB_MODE", "cycle")
    assert driver.main([*case.args, "--max-passes", "3"]) == 2
    lines = output(capsys)
    assert "loop stop max_passes" in lines
    assert lines[-2:] == ["check I4 FAIL", "FAILED at S6: ValueError"]
    assert not case.release.exists()
    shadow = json.loads((case.sealed / "i4_shadow/manifest.json").read_text())
    assert shadow["shortfall"] == {"tree/tiny/plain": {"quota": 2, "got": 1}}


@pytest.mark.parametrize("case", [pytest.param(1, id="short_cell")], indirect=True)
def test_sealed_converged_rejects_pre_cap_shortfall(case, capsys):
    # Zero drops on the last allowed pass still means convergence.
    assert driver.main([*case.args, "--max-passes", "3"]) == 2
    lines = output(capsys)
    assert "loop stop converged" in lines
    assert lines[-2:] == ["check I4 FAIL", "FAILED at S6: ValueError"]
    assert not case.release.exists()
    assert not (case.sealed / "i4_shadow").exists()


def test_sealed_max_passes_stops_topup_on_last_checked_pass(case, capsys, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "cycle")
    calls = []
    build = driver.Driver.build

    def record_build(self, stage, *args, **kwargs):
        if stage == "topup":
            calls.append(stage)
        return build(self, stage, *args, **kwargs)

    monkeypatch.setattr(driver.Driver, "build", record_build)
    result = driver.main([*case.args, "--max-passes", "3"])
    lines = output(capsys)
    assert [line for line in lines if line.startswith("check I1 ")] == ["check I1 PASS"]
    assert result == 0
    assert len(calls) == sum(line.startswith("pass ") for line in lines) == 3


def test_sealed_loop_stop_allowlist_rejects_trailing_details():
    assert SAFE_LINE.fullmatch("loop stop max_passes")
    assert not SAFE_LINE.fullmatch("loop stop max_passes cells 3")


def test_sealed_child_error_only_prints_exception_class(case, capsys, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "error")
    assert driver.main(case.args) == 2
    lines = output(capsys)
    assert lines[-2:] == ["stage S4 start", "FAILED at S4: CalledProcessError"]
    assert "private RasterMismatch building/tiny/varied/12" in (case.sealed / "logs/topup_1.log").read_text()
    assert "Traceback" in (case.sealed / "logs/driver_error.log").read_text()
    assert not case.release.exists()


def test_sealed_heartbeat_during_silent_held_pass(case, capsys, monkeypatch):
    assert driver.HEARTBEAT_SECONDS == 300
    monkeypatch.setattr(driver, "HEARTBEAT_SECONDS", 0.03)
    monkeypatch.setenv("STUB_MODE", "slow")
    assert driver.main(case.args) == 0
    lines = output(capsys)
    assert any(line.startswith("heartbeat S3 ") for line in lines)


def test_sealed_zero_new_ok_never_calls_contamination(case, capsys, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "zero")
    assert driver.main(case.args) == 0
    lines = output(capsys)
    assert [line for line in lines if line.startswith("pass ")] == [
        "pass 1 new_rows 1 new_ok 0 seen_drops 0 held_drops 0"
    ]
    assert not (case.sealed / "logs/seen_1.log").exists()
    assert not (case.sealed / "logs/held_2.log").exists()


def test_sealed_restart_refuses_a_symlink_output(case, capsys):
    other = case.sealed.with_name("other")
    other.mkdir()
    (other / "keep-me").touch()
    case.sealed.symlink_to(other, target_is_directory=True)
    assert driver.main([*case.args, "--restart"]) == 2
    assert output(capsys) == ["stage S0 start", "FAILED at S0: ValueError"]
    assert (other / "keep-me").is_file()


def test_sealed_argument_errors_are_sanitized(capsys):
    assert driver.main(["--unknown-private-argument"]) == 2
    assert output(capsys) == ["stage S0 start", "FAILED at S0: ValueError"]


def test_sealed_zero_max_passes_is_a_sanitized_argument_error(case, capsys):
    assert driver.main([*case.args, "--max-passes", "0"]) == 2
    assert output(capsys) == ["stage S0 start", "FAILED at S0: ValueError"]
    assert not case.sealed.exists()
    assert not case.release.exists()


def test_sealed_accepts_a_short_train_cell_at_the_seed_cap(case, capsys, monkeypatch):
    monkeypatch.setenv("STUB_MODE", "cap")
    assert driver.main(case.args) == 0
    lines = output(capsys)
    assert "check I4 PASS" in lines
    assert "final programs 4 short_cells 1" in lines
    stop = json.loads((case.sealed / "loop_stop.json").read_text())
    assert stop["shortfall_reasons"] == {"building/tiny/varied": "cap"}


def test_sealed_stages_privately_and_copies_manifest_last_across_filesystems(case, capsys, monkeypatch):
    import errno

    rename = Path.rename
    copy = driver.shutil.copyfile
    copies = []

    def cross_device(source, target):
        if target == case.release:
            assert source.is_relative_to(case.sealed)
            assert sorted(path.name for path in case.public.iterdir()) == sorted(driver.DATASET_FILES)
            raise OSError(errno.EXDEV, "separate filesystems")
        return rename(source, target)

    def record_copy(source, target):
        if target.parent == case.release:
            copies.append(target.name)
        return copy(source, target)

    monkeypatch.setattr(Path, "rename", cross_device)
    monkeypatch.setattr(driver.shutil, "copyfile", record_copy)
    assert driver.main(case.args) == 0
    output(capsys)
    assert copies == ["programs.jsonl", "canaries.jsonl", "manifest.json"]
    manifest = json.loads((case.release / "manifest.json").read_text())
    assert manifest["sealed_files_sha256"] == {
        str(path.relative_to(case.sealed)): sha(path) for path in case.sealed.rglob("*") if path.is_file()
    }
