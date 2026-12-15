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


def _write_transcript(tmp_path, rows, name="t.jsonl"):
    """rows: dicts become JSON lines, strings are written as they are (to build broken lines)."""
    src = tmp_path / name
    src.write_text(
        "".join(r if isinstance(r, str) else json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    return src


def _transcript(*args):
    res = _run_compact(*args, "--transcript")
    assert res.returncode == 0, res.stderr
    return res.stdout.splitlines()


def test_transcript_entries_in_file_order_and_results_matched_by_id(tmp_path):
    src = _write_transcript(tmp_path, [
        {"type": "user", "timestamp": "2026-12-15T10:00:00.123Z", "message": {"content": "do it"}},
        {"type": "assistant", "timestamp": "2026-12-15T10:00:01Z", "message": {"content": [
            {"type": "text", "text": "running"},
            {"type": "thinking", "thinking": "x" * 40},
            {"type": "tool_use", "id": "a", "name": "Read", "input": {"path": "one.txt"}},
            {"type": "tool_use", "id": "b", "name": "Bash", "input": {"command": "echo hi"}},
        ]}},
        {"type": "user", "timestamp": "2026-12-15T10:00:02Z", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "b", "content": "B-res-1\nB-res-2"},
            {"type": "tool_result", "tool_use_id": "a", "content": [{"type": "text", "text": "A-res"}]},
        ]}},
    ])
    lines = _transcript(str(src))
    assert lines[0].startswith(f"# {src} kind=transcript ")
    assert lines[1:] == [
        "#1 10:00:00 user: do it",
        "#2 10:00:01 assistant: running",
        "#2 10:00:01 thinking: 40 chars",
        '#2 10:00:01 tool_use Read: path="one.txt"',
        "#3 10:00:02 tool_result ok 5 bytes",
        "A-res",
        '#2 10:00:01 tool_use Bash: command="echo hi"',
        "#3 10:00:02 tool_result ok 15 bytes",
        "B-res-1",
        "B-res-2",
        "tools: Read=1 Bash=1",
        "errors: 0",
        "left out: 40 chars",
    ]


def test_transcript_error_result_in_full_other_rows_and_broken_line(tmp_path):
    err = "\n".join(f"error line {i}" for i in range(7))
    summary = json.dumps({"type": "summary", "x": 1})
    system = json.dumps({"type": "system", "message": {"content": "be nice"}})
    broken = "not json at all"
    src = _write_transcript(tmp_path, [
        summary + "\n",
        system + "\n",
        broken + "\n",
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t", "name": "Bash", "input": {"command": "false"}}]}},
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t", "is_error": True, "content": err}]}},
        {"type": "assistant", "message": {"content": "after the error"}},
    ])
    lines = _transcript(str(src))
    assert lines[1] == "other rows: summary=1 system=1"
    assert lines[2] == "broken lines: 1"
    assert "be nice" not in lines
    assert lines[3] == f"#3 (not JSON, {len(broken)} chars skipped)"
    assert '#4 tool_use Bash: command="false"' in lines
    assert f"#5 tool_result ERROR {len(err.encode('utf-8'))} bytes" in lines
    assert "#6 assistant: after the error" in lines
    err_at = next(i for i, ln in enumerate(lines) if "tool_result ERROR" in ln)
    assert lines[err_at + 1:err_at + 8] == [f"error line {i}" for i in range(7)]
    assert lines[-2:] == ["errors: 1", f"left out: {len(summary) + len(system) + len(broken)} chars"]


def test_transcript_cuts_long_strings_and_full_prints_them(tmp_path):
    cmd, note = "c" * 250, "v" * 250
    body = "\n".join(f"out {i}" for i in range(10))
    elided = sum(len(f"out {i}") + 1 for i in range(3, 7))
    src = _write_transcript(tmp_path, [
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t", "name": "Bash", "input": {"command": cmd, "note": note}}]}},
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t", "content": body}]}},
    ])

    lines = _transcript(str(src))
    call = next(ln for ln in lines if "tool_use Bash" in ln)
    assert f'command="{cmd}"' in call
    assert f'note="{"v" * 160}"...(+90 chars)' in call
    assert "... 4 lines ..." in lines
    assert "out 4" not in lines and "out 7" in lines
    assert lines[-1] == f"left out: {90 + elided} chars"

    call_only = _transcript(str(src), "--full", "1")
    call = next(ln for ln in call_only if "tool_use Bash" in ln)
    assert f'note="{note}"' in call and "chars)" not in call
    assert "... 4 lines ..." in call_only
    assert call_only[-1] == f"left out: {elided} chars"

    result_only = _transcript(str(src), "--full", "2")
    assert "... 4 lines ..." not in result_only
    assert [f"out {i}" for i in range(10)] == [ln for ln in result_only if ln.startswith("out ")]
    assert result_only[-1] == "left out: 90 chars"


def test_transcript_error_over_forty_lines_counts_exactly(tmp_path):
    for tail, extra in (("", 1), ("\n", 0)):
        err = "\n".join(f"err line {i}" for i in range(45)) + tail
        src = _write_transcript(tmp_path, [
            {"type": "assistant", "message": {"content": [
                {"type": "tool_use", "id": "t", "name": "Bash", "input": {"command": "false"}}]}},
            {"type": "user", "message": {"content": [
                {"type": "tool_result", "tool_use_id": "t", "is_error": True, "content": err}]}},
        ], name=f"e{len(tail)}.jsonl")
        lines = _transcript(str(src))
        body = [f"err line {i}" for i in range(40)]
        at = next(i for i, ln in enumerate(lines) if "tool_result ERROR" in ln)
        assert lines[at + 1:at + 41] == body
        assert lines[at + 41] == "... 5 more lines"
        dropped = sum(len(f"err line {i}") + 1 for i in range(40, 45)) - extra
        assert lines[-1] == f"left out: {dropped} chars"


def test_transcript_full_prints_a_thinking_block_whole(tmp_path):
    src = _write_transcript(tmp_path, [
        {"type": "assistant", "message": {"content": [{"type": "thinking", "thinking": "t" * 300}]}},
    ])
    assert _transcript(str(src))[1:] == [
        "#1 thinking: 300 chars",
        "errors: 0",
        "left out: 300 chars",
    ]
    assert _transcript(str(src), "--full", "1")[1:] == [
        f"#1 thinking: {'t' * 300}",
        "errors: 0",
        "left out: 0 chars",
    ]


def test_transcript_unmatched_result_and_duplicate_ids(tmp_path):
    src = _write_transcript(tmp_path, [
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "dup", "name": "A", "input": {}},
            {"type": "tool_use", "id": "dup", "name": "B", "input": {}},
            {"type": "tool_use", "id": "None", "name": "C", "input": {}},
        ]}},
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "dup", "content": "first"},
            {"type": "tool_result", "tool_use_id": "dup", "content": "second"},
            {"type": "tool_result", "content": "no id"},
        ]}},
    ])
    assert _transcript(str(src))[1:] == [
        "#1 tool_use A",
        "#2 tool_result ok 5 bytes",
        "first",
        "#1 tool_use B",
        "#2 tool_result ok 6 bytes",
        "second",
        "#1 tool_use C",
        "#2 tool_result (unmatched) ok 5 bytes",
        "no id",
        "tools: A=1 B=1 C=1",
        "errors: 0",
        "left out: 0 chars",
    ]


def test_transcript_non_text_parts_are_counted(tmp_path):
    shot = {"type": "image", "source": {"media_type": "image/png", "data": "A" * 40}}
    shot_len = len(json.dumps(shot, separators=(",", ":")))
    ref = {"type": "tool_reference", "ref": "x"}
    ref_len = len(json.dumps(ref, separators=(",", ":")))
    src = _write_transcript(tmp_path, [
        {"type": "assistant", "timestamp": "2026-12-15T09:00:00Z", "message": {"content": [
            {"type": "tool_use", "id": "t", "name": "Read", "input": {"path": "p"}},
            {"type": "image", "source": {"data": "z" * 10}},
        ]}},
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t", "content": [
                {"type": "text", "text": "seen"}, shot, ref]}]}},
    ])
    block_len = len(json.dumps({"type": "image", "source": {"data": "z" * 10}}, separators=(",", ":")))
    assert _transcript(str(src))[1:] == [
        '#1 09:00:00 tool_use Read: path="p"',
        "#2 tool_result ok 4 bytes",
        f"[image, {shot_len} chars left out]",
        f"[tool_reference, {ref_len} chars left out]",
        "seen",
        f"#1 09:00:00 image: [{block_len} chars left out]",
        "tools: Read=1",
        "errors: 0",
        f"left out: {shot_len + ref_len + block_len} chars",
    ]


def test_transcript_max_lines_keeps_the_footer(tmp_path):
    src = _write_transcript(tmp_path, [
        {"type": "user", "message": {"content": "\n".join(f"line {i}" for i in range(30))}},
    ])
    lines = _transcript(str(src), "--max-lines", "5")
    assert lines[1:] == [
        "#1 user: line 0",
        "line 1",
        "line 2",
        "# ... 27 more lines omitted (use --max-lines 0 to see all)",
        "errors: 0",
        "left out: 0 chars",
    ]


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
