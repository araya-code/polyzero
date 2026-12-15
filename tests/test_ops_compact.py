"""Tests for scripts/ops/compact.py (tests/test_compact.py is for polyzero/search/compact.py)."""
import ast
import json
import statistics
import subprocess
import sys
from pathlib import Path

COMPACT_PY = Path(__file__).resolve().parents[1] / "scripts" / "ops" / "compact.py"


def _run_compact(*args):
    return subprocess.run(
        [sys.executable, str(COMPACT_PY), *args],
        capture_output=True,
        text=True,
    )


def _typed_tree(v):
    if isinstance(v, dict):
        return {k: _typed_tree(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_typed_tree(val) for val in v]
    if isinstance(v, float):
        return ("float", repr(v))
    return (type(v).__name__, v)


def test_compact_rows_round_trip(tmp_path):
    rows = [
        {
            "nested": {"a": 1, "b": "x"},
            "flag": True,
            "num_bool": 1,
            "mix": True,
            "int_or_float": 1,
            "str_num": "1",
            "empty_list": [],
            "maybe_null": None,
            "text": "plain",
            "long_float": 0.12345678901234567,
            "const_col": "same",
        },
        {
            "nested": {"a": 1, "b": "x"},
            "flag": False,
            "num_bool": 0,
            "mix": 1,
            "int_or_float": 1.0,
            "str_num": "1.0",
            "empty_list": [],
            "maybe_null": "null",
            "text": 'tab\there\nline\t"quoted"',
            "long_float": 1e-12,
            "const_col": "same",
        },
        {
            "nested": {"a": 2},
            "flag": True,
            "num_bool": 1,
            "mix": False,
            "int_or_float": 1,
            "str_num": "",
            "empty_list": [1, 2],
            "text": '"',
            "long_float": -0.0,
            "const_col": "same",
        },
    ]
    src = tmp_path / "data.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    res_rows = _run_compact(str(src), "--rows")
    assert res_rows.returncode == 0, res_rows.stderr
    assert "note: booleans as 1/0" in res_rows.stdout
    assert "const: const_col=same" in res_rows.stdout

    tsv_file = tmp_path / "compact.tsv"
    tsv_file.write_text(res_rows.stdout, encoding="utf-8")
    res_restore = _run_compact(str(tsv_file), "--restore")
    assert res_restore.returncode == 0, res_restore.stderr

    restored = [json.loads(ln) for ln in res_restore.stdout.splitlines() if ln.strip()]
    assert restored == rows
    assert [_typed_tree(r) for r in restored] == [_typed_tree(r) for r in rows]


def test_compact_profile_and_by_exact_numbers(tmp_path):
    rows = []
    for i in range(20):
        rows.append({
            "kind": "a" if i < 10 else "b",
            "ok": i % 3 != 0,
            "score": 0.5 + i * 0.25,
            "const": 42,
            **({"extra": i} if i % 2 == 0 else {}),
        })
    src = tmp_path / "metrics.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    prof = _run_compact(str(src))
    assert prof.returncode == 0, prof.stderr
    out = prof.stdout
    assert out.startswith(f"# {src} kind=rows ")
    assert "const: const=42" in out
    assert "absent: extra=10" in out
    assert "kind: a=10 b=10" in out

    scores = [r["score"] for r in rows]
    score_line = next(ln for ln in out.splitlines() if ln.startswith("score: "))
    assert (
        score_line
        == f"score: min={repr(min(scores))} med={repr(statistics.median(scores))} "
        f"max={repr(max(scores))} distinct={len(set(scores))}"
    )

    by = _run_compact(str(src), "--by", "kind")
    assert by.returncode == 0, by.stderr
    by_lines = by.stdout.splitlines()
    hdr_idx = next(i for i, ln in enumerate(by_lines) if ln.startswith("kind\t"))
    header = by_lines[hdr_idx].split("\t")
    assert header == ["kind", "n", "ok", "const", "extra", "score"]
    idx = {name: i for i, name in enumerate(header)}
    for grp_line in by_lines[hdr_idx + 1:]:
        parts = grp_line.split("\t")
        k = parts[idx["kind"]]
        grp = [r for r in rows if r["kind"] == k]
        assert int(parts[idx["n"]]) == len(grp)
        assert int(parts[idx["ok"]]) == sum(1 for r in grp if r["ok"] is True)
        assert parts[idx["const"]] == "42/42.0/42"
        g_scores = [r["score"] for r in grp]
        s_min, s_med, s_max = (float(x) for x in parts[idx["score"]].split("/"))
        assert (s_min, s_med, s_max) == (min(g_scores), statistics.median(g_scores), max(g_scores))
        g_extra = [r["extra"] for r in grp if "extra" in r]
        e_min, e_med, e_max = (float(x) for x in parts[idx["extra"]].split("/"))
        assert (e_min, e_med, e_max) == (min(g_extra), statistics.median(g_extra), max(g_extra))

    filtered = _run_compact(str(src), "--where", "kind=b", "--cols", "ok,score", "--by", "kind")
    assert filtered.returncode == 0, filtered.stderr
    assert "rows: 10/20 (filtered" in filtered.stdout
    assert "cols: 2/5 (" in filtered.stdout
    assert "b\t10\t" in filtered.stdout


def test_compact_object_json(tmp_path):
    obj = {
        "meta": {"git": "abc123", "threads": 4},
        "vec": [1, 2, 3, 4],
        "presets": {
            "p1": {"fp32": {"speed": 100.5, "mem": 512}, "bf16": {"speed": 200.5, "mem": 256}},
            "p2": {"fp32": {"speed": 50.25, "mem": 1024}, "bf16": {"speed": 110.25, "mem": 512}},
        },
    }
    src = tmp_path / "obj.json"
    src.write_text(json.dumps(obj), encoding="utf-8")
    res = _run_compact(str(src))
    assert res.returncode == 0, res.stderr
    assert "kind=object" in res.stdout.splitlines()[0]
    assert "vec: [1, 2, 3, 4]" in res.stdout
    assert "p1\tfp32\t100.5\t512" in res.stdout
    assert "p2\tbf16\t110.25\t512" in res.stdout


def test_compact_log_error_survives_and_traceback_dedup(tmp_path):
    lines = [f"2026-12-15 10:00:{i % 60:02d} step {i} loss={1.0 / (i + 1):.4f} id=0x{i:04x}" for i in range(500)]
    lines.append("ERROR: step 500 exploded at /tmp/run_12/ckpt")
    lines.append("ERROR: step 501 exploded at /tmp/run_13/ckpt")
    lines.extend([
        "Traceback (most recent call last):",
        '  File "train.py", line 42, in step',
        "    loss.backward()",
        "RuntimeError: nan gradient",
    ])
    lines.extend(
        f"2026-12-15 10:01:{i % 60:02d} step {i + 501} loss={1.0 / (i + 502):.4f} id=0x{i:04x}"
        for i in range(500)
    )
    lines.extend([
        "Traceback (most recent call last):",
        '  File "train.py", line 42, in step',
        "    loss.backward()",
        "RuntimeError: nan gradient",
    ])
    lines.extend([f"final line {k}" for k in range(5)])

    src = tmp_path / "run.log"
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    res = _run_compact(str(src))
    assert res.returncode == 0, res.stderr
    out_lines = res.stdout.splitlines()
    assert "ERROR: step 500 exploded at /tmp/run_12/ckpt" in out_lines
    assert "ERROR: step 501 exploded at /tmp/run_13/ckpt" in out_lines
    assert any(ln.startswith("x1000 first: ") and " | last: " in ln for ln in out_lines)
    assert any("Traceback (most recent call last): [x2]" in ln for ln in out_lines)
    assert out_lines[-5:] == [f"final line {k}" for k in range(5)]


def test_compact_max_lines_cut_announced(tmp_path):
    src = tmp_path / "notes.md"
    src.write_text("\n".join(f"line {i}" for i in range(100)) + "\n", encoding="utf-8")
    res = _run_compact(str(src), "--max-lines", "10")
    assert res.returncode == 0, res.stderr
    out_lines = res.stdout.splitlines()
    assert "kind=markdown unchanged" in out_lines[0]
    assert len(out_lines) == 12
    assert "90 more lines omitted" in out_lines[-1]
    assert "--max-lines 0" in out_lines[-1]


def test_compact_refuses_held_out_and_symlink(tmp_path):
    h1_dir = tmp_path / "targets" / "h1"
    h2_dir = tmp_path / "targets" / "h2"
    h1_dir.mkdir(parents=True)
    h2_dir.mkdir(parents=True)
    secret1 = h1_dir / "secret.jsonl"
    secret2 = h2_dir / "secret.json"
    secret1.write_text('{"x": 1}\n', encoding="utf-8")
    secret2.write_text('{"x": 2}\n', encoding="utf-8")

    upper_h1 = tmp_path / "H1"
    upper_h1.mkdir()
    secret_upper = upper_h1 / "x.txt"
    secret_upper.write_text("secret\n", encoding="utf-8")

    link = tmp_path / "benign_name.jsonl"
    link.symlink_to(secret1)

    for bad in (secret1, secret2, secret_upper, link):
        res = _run_compact(str(bad))
        assert res.returncode == 2
        assert res.stdout == ""


def test_compact_python_outline_matches_ast():
    target = Path(__file__).resolve().parents[1] / "polyzero" / "model" / "decode_v1.py"
    tree = ast.parse(target.read_text(encoding="utf-8"))
    expected = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            expected[node.name] = (node.lineno, node.end_lineno)
        elif isinstance(node, ast.ClassDef):
            expected[node.name] = (node.lineno, node.end_lineno)
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    expected[f"{node.name}.{child.name}"] = (child.lineno, child.end_lineno)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            expected[node.targets[0].id] = (node.lineno, node.end_lineno)

    res = _run_compact(str(target))
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()[1:]
    found = {}
    cur_cls = None
    for ln in lines:
        if ln.startswith('"""'):
            continue
        indented = ln.startswith("  ")
        body = ln.strip()
        rng, rest = body.split(" ", 1)
        s, e = (int(x) for x in rng[1:].split("-"))
        if rest.startswith("class "):
            cur_cls = rest.split()[1].split("(")[0]
            found[cur_cls] = (s, e)
        elif rest.startswith(("def ", "async def ")):
            fn = rest.split("def ", 1)[1].split("(", 1)[0]
            key = f"{cur_cls}.{fn}" if indented and cur_cls else fn
            found[key] = (s, e)
        elif not indented and " = " in rest:
            cur_cls = None
            name = rest.split(" = ", 1)[0]
            found[name] = (s, e)

    assert found == expected


def test_odd_keys_and_line_separators_round_trip(tmp_path):
    """Keys with dots, blanks, =, quotes or # never collide; \\x85 and \\u2028 inside a string do not cut a row."""
    rows = [
        {"a.b": 1, "a": {"b": 2, "": None}, "x y": "p\u2028q", "#h": True, "p=q": "s\x85t", "const: c": [1], "k\"q": 3},
        {"a.b": 5, "a": {"b": 2, "": 7}, "x y": "", "#h": False, "p=q": "s\x85t", "const: c": [1], "t\tu": {"v.w": 1.0}},
        {},
    ]
    src, tsv = tmp_path / "odd.jsonl", tmp_path / "odd.tsv"
    for sub in (rows, rows[:2], rows[:1]):
        src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sub) + "\n", encoding="utf-8")
        tsv.write_text(_run_compact(str(src), "--rows").stdout, encoding="utf-8")
        out = _run_compact(str(tsv), "--restore")
        assert out.returncode == 0, out.stderr
        assert [_typed_tree(json.loads(x)) for x in out.stdout.split("\n") if x] == [_typed_tree(r) for r in sub]


def test_profile_counts_nulls(tmp_path):
    src = tmp_path / "n.jsonl"
    src.write_text("".join(json.dumps({"v": None if i < 3 else i}) + "\n" for i in range(20)), encoding="utf-8")
    assert "v: min=3 med=11 max=19 distinct=18 null=3" in _run_compact(str(src)).stdout


def test_restore_refuses_a_cut_or_incomplete_table(tmp_path):
    src, tsv = tmp_path / "c.jsonl", tmp_path / "c.tsv"
    src.write_text("".join(json.dumps({"v": i, "s": f"# ... {i}"}) + "\n" for i in range(30)), encoding="utf-8")
    cut = _run_compact(str(src), "--rows", "--max-lines", "10").stdout
    full = _run_compact(str(src), "--rows", "--max-lines", "0").stdout
    tsv.write_text(full, encoding="utf-8")
    restored = _run_compact(str(tsv), "--restore").stdout.splitlines()
    assert [json.loads(x) for x in restored] == [json.loads(x) for x in src.read_text(encoding="utf-8").splitlines()]
    for bad in (cut, "\n".join(full.split("\n")[:-3]) + "\n"):
        tsv.write_text(bad, encoding="utf-8")
        res = _run_compact(str(tsv), "--restore")
        assert res.returncode != 0 and res.stdout == "" and "refusing" in res.stderr
