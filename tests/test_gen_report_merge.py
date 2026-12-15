import hashlib
import json
import shutil
from types import SimpleNamespace

import pytest

from polyzero.gen import report


CHEST = "treasure_chest"
FENCE = "fence_section"


def _json(folder):
    return json.loads((folder / "report.json").read_text())


def _rows(folder):
    return [json.loads(line) for line in (folder / "rows.jsonl").read_text().splitlines()]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("gen_reports")
    chest, fence, whole = (root / name for name in ("chest", "fence", "whole"))
    for folder, kinds in ((chest, CHEST), (fence, FENCE), (whole, f"{CHEST},{FENCE}")):
        report.main(["--out", str(folder), "--kinds", kinds, "--seeds", "2", "--throughput-seeds", "1",
                     "--workers", "4"])
    return chest, fence, whole


def test_merge_matches_whole_report(runs, tmp_path):
    chest, fence, whole = runs
    out = tmp_path / "merged"
    verdict = report.main(["--out", str(out), "--merge", str(fence), str(chest)])
    assert (out / "rows.jsonl").read_bytes() == (fence / "rows.jsonl").read_bytes() + (chest / "rows.jsonl").read_bytes()
    # Generation timing varies between independent runs.
    assert [{k: v for k, v in r.items() if k != "gen_s"} for r in _rows(out)] == [
        {k: v for k, v in r.items() if k != "gen_s"} for r in _rows(whole)]

    merged, expected = _json(out), _json(whole)
    meta, whole_meta = merged.pop("meta"), expected.pop("meta")
    assert verdict == meta["verdict"] == whole_meta["verdict"]
    assert merged == expected
    assert "throughput" not in meta
    assert meta["parts"] == [
        {"folder": str(folder), "kinds": [kind], "rows": len(_rows(folder)), "workers": 4,
         "throughput": _json(folder)["meta"]["throughput"]}
        for folder, kind in ((fence, FENCE), (chest, CHEST))]
    md = (out / "report.md").read_text()
    for part in meta["parts"]:
        assert md.count(f"`{part['folder']}`") == 1
        assert f"({part['kinds'][0]}, {part['rows']} rows)" in md
    assert md.count("programs/s") == 2
    for kind, sheet in merged["sheets"].items():
        assert (out / sheet["png"]).read_bytes() == (whole / sheet["png"]).read_bytes(), kind


def test_merge_selects_only_requested_kinds(runs, tmp_path):
    chest, fence, whole = runs
    selected = tmp_path / "selected"
    report.main(["--out", str(selected), "--merge", f"{whole}:{FENCE}", str(chest)])
    assert (selected / "rows.jsonl").read_bytes() == b"".join(
        line for line in (whole / "rows.jsonl").read_bytes().splitlines(keepends=True)
        if json.loads(line)["kind"] == FENCE) + (chest / "rows.jsonl").read_bytes()
    assert _json(selected)["meta"]["parts"][0]["kinds"] == [FENCE]
    assert _json(selected)["code"][FENCE] == _json(fence)["code"][FENCE]


@pytest.mark.parametrize(("defect", "reason"), [
    ("duplicate", "duplicate row"),
    ("seed_gap", "expected 0..1"),
    ("seed_range", "invalid seed"),
    ("missing_cell", "has 0 seeds"),
    ("seed_count", "inconsistent seed count"),
    ("missing_code", "code is missing"),
    ("wrong_code", "differs from current code"),
    ("missing_kind", "no rows for kind"),
])
def test_merge_refuses_bad_parts(runs, tmp_path, capsys, defect, reason):
    chest, fence, _ = runs
    part = tmp_path / "part"
    part.mkdir()
    path = part / "rows.jsonl"
    shutil.copyfile(chest / path.name, path)
    data, rows = _json(chest), _rows(chest)
    specs = [str(fence), str(part)]
    if defect == "duplicate":
        specs.append(str(chest))
    elif defect == "seed_gap":
        rows.pop(0)
    elif defect == "seed_range":
        rows[1]["seed"] = 2
    elif defect == "missing_cell":
        del rows[:2]
    elif defect == "seed_count":
        data["meta"]["seeds"] += 1
    elif defect == "missing_code":
        del data["code"]
    elif defect == "wrong_code":
        data["code"][CHEST]["polyzero/gen/grammar.py"] = "0" * 64
    elif defect == "missing_kind":
        specs[-1] += f":{CHEST},{FENCE}"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (part / "report.json").write_text(json.dumps(data))

    out = tmp_path / "refused"
    with pytest.raises(SystemExit) as error:
        report.main(["--out", str(out), "--merge", *specs])
    assert error.value.code == 1
    assert reason in capsys.readouterr().err
    assert not out.exists()


def test_hashes_kind_grammar_and_imported_parts(tmp_path, monkeypatch):
    gen = tmp_path / "polyzero" / "gen"
    kind = gen / "kinds" / "example.py"
    kind.parent.mkdir(parents=True)
    kind.write_text("from ..parts_relative import part\nfrom .. import parts_package as parts\n"
                    "import polyzero.gen.parts_absolute as absolute\n"
                    "from polyzero.gen.parts_absolute import part\n")
    sources = [kind, gen / "grammar.py", gen / "parts_relative.py", gen / "parts_package.py",
               gen / "parts_absolute.py"]
    for source in sources[1:] + [gen / "parts_unused.py"]:
        source.write_text(f"# {source.name}\n")
    monkeypatch.setattr(report, "GEN", gen)
    module = SimpleNamespace(__file__=kind, __package__="polyzero.gen.kinds")
    assert report._code(module) == {
        source.relative_to(tmp_path).as_posix(): hashlib.sha256(source.read_bytes()).hexdigest()
        for source in sources}


def test_empty_hard_shares_are_not_misses(tmp_path):
    rows = [{"kind": FENCE, "budget": "tiny", "preset": "hard", "seed": 0, "built": False, "error": "GenError: test"}]
    meta = {"seeds": 1, "actions_sha256": "", "parts": []}
    assert report._write_report(rows, tmp_path, None, meta, {})["hard"] == "PASS"
    hard = _json(tmp_path)["hard"]
    assert hard["small_colour"]["pool"] == [FENCE]
    assert hard["tilted"]["pool"] == []
    assert "| small_colour | fence_section | 0 | n/a | 29.0% | n/a |" in (tmp_path / "report.md").read_text()
