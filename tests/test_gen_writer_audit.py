import json
import sys

import pytest

from scripts import gen_writer_audit


DEST = "/export/writer"
SLUG = "nature_a"
FORMATS = ("claude", "codex", "gemini")
WRITE_PATH = f"{DEST}/tests/test_gen_{SLUG}.py"


def claude_tool(name, args):
    return {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "name": name, "input": args}],
        },
    }


def codex_record(kind, **payload):
    return {"type": kind, "payload": payload}


def codex_tool(name, args, custom=False):
    if custom:
        return codex_record("response_item", type="custom_tool_call", name=name, input=args)
    return codex_record("response_item", type="function_call", name=name, arguments=json.dumps(args))


def gemini_tool(name, args):
    return {"type": "PLANNER_RESPONSE", "status": "DONE", "tool_calls": [{"name": name, "args": args}]}


def shell(provider, command, cwd=DEST):
    if provider == "claude":
        return claude_tool("Bash", {"command": f"cd {cwd} && {command}"})
    if provider == "codex":
        code = f"text(await tools.exec_command({{cmd:{json.dumps(command)},workdir:{json.dumps(cwd)}}}))"
        return codex_tool("exec", code, custom=True)
    return gemini_tool("run_command", {"CommandLine": f"cd {cwd} && {command}"})


def patch(path):
    return f"*** Begin Patch\n*** Add File: {path}\n+content\n*** End Patch\n"


def write(provider, path):
    if provider == "claude":
        return claude_tool("Write", {"file_path": path, "content": "content"})
    if provider == "codex":
        code = f"text(await tools.apply_patch({json.dumps(patch(path))}))"
        return codex_tool("exec", code, custom=True)
    return gemini_tool("write_file", {"Path": path, "Content": "content"})


def other_tool(provider, name):
    tool = {"claude": claude_tool, "codex": codex_tool, "gemini": gemini_tool}[provider]
    return tool(name, {})


def conversation(provider, tools):
    if provider == "claude":
        return [
            {"type": "user", "message": {"role": "user", "content": "Start"}},
            *tools,
            {
                "type": "assistant",
                "message": {"role": "assistant", "stop_reason": "end_turn", "content": [
                    {"type": "text", "text": "Finished"},
                ]},
            },
            {"type": "cost-state"},
        ]
    if provider == "codex":
        return [
            codex_record("session_meta", cwd=DEST),
            codex_record("event_msg", type="task_started", turn_id="turn-1"),
            codex_record("turn_context", cwd=DEST),
            *tools,
            codex_record(
                "response_item", type="message", role="assistant", phase="final_answer", status="completed",
                content=[{"type": "output_text", "text": "Finished"}],
            ),
            codex_record("event_msg", type="task_complete", turn_id="turn-1"),
        ]
    return [
        {"type": "USER_INPUT", "status": "DONE", "content": "Start"},
        *tools,
        {"type": "GENERIC", "status": "DONE", "content": "Tool result"},
        {"type": "PLANNER_RESPONSE", "status": "DONE", "content": "Finished"},
    ]


def transcript(tmp_path, provider, rows):
    if provider == "gemini":
        rows = [dict(row, step_index=i) for i, row in enumerate(rows)]
    data = "".join(json.dumps(row) + "\n" for row in rows)
    path = tmp_path / "transcript_full.jsonl"
    path.write_text(data)
    if provider == "gemini":
        chunks = tmp_path / "chunks" / "transcript_full"
        chunks.mkdir(parents=True)
        # Native chunks are byte slices, which may split a JSONL record.
        midpoint = len(data) // 2
        (chunks / "00000000.jsonl").write_text(data[:midpoint])
        (chunks / "00000001.jsonl").write_text(data[midpoint:])
    return path


def audit(path, provider, monkeypatch, capsys):
    options = [] if provider == "claude" else ["--format", provider]
    monkeypatch.setattr(sys, "argv", ["gen_writer_audit.py", str(path), DEST, SLUG, *options])
    with pytest.raises(SystemExit) as result:
        gen_writer_audit.main()
    output = capsys.readouterr().out
    assert "calls:" in output
    assert "violations:" in output
    return result.value.code, output


@pytest.mark.parametrize("provider", FORMATS)
def test_clean_log(provider, tmp_path, monkeypatch, capsys):
    path = transcript(tmp_path, provider, conversation(provider, [
        shell(provider, "cat docs/example.md"), write(provider, WRITE_PATH),
    ]))
    code, output = audit(path, provider, monkeypatch, capsys)
    write_tool = "Edit" if provider == "codex" else "Write"
    assert code == 0
    assert output == f'calls: {{"Bash": 1, "{write_tool}": 1}}\nviolations: 0\n'


@pytest.mark.parametrize("provider", FORMATS)
def test_read_outside_destination(provider, tmp_path, monkeypatch, capsys):
    if provider == "claude":
        tool = claude_tool("Read", {"file_path": "/other/a"})
    elif provider == "codex":
        tool = shell(provider, "cat /other/a")
    else:
        tool = gemini_tool("read_file", {"Path": "/other/a"})
    path = transcript(tmp_path, provider, conversation(provider, [tool]))
    code, output = audit(path, provider, monkeypatch, capsys)
    assert code == 1
    assert "path /other/a" in output


@pytest.mark.parametrize("provider", FORMATS)
@pytest.mark.parametrize(("case", "why"), [
    ("git", "banned command"),
    ("web", "not allowed"),
    ("write", "write outside the write paths"),
    ("unknown_tool", "not allowed"),
    ("python", "python without PYTHONPATH=DEST"),
    ("cwd", "does not start with cd DEST"),
])
def test_tool_violations(provider, case, why, tmp_path, monkeypatch, capsys):
    tools = {
        "git": shell(provider, "git status"),
        "web": other_tool(provider, {"claude": "WebSearch", "codex": "web__run", "gemini": "web_search"}[provider]),
        "write": write(provider, f"{DEST}/polyzero/gen/report.py"),
        "unknown_tool": other_tool(provider, "unexpected_tool"),
        "python": shell(provider, f"{gen_writer_audit.PY} -V"),
        "cwd": shell(provider, "cat a", cwd="/other"),
    }
    path = transcript(tmp_path, provider, conversation(provider, [tools[case]]))
    code, output = audit(path, provider, monkeypatch, capsys)
    assert code == 1
    assert why in output


@pytest.mark.parametrize("provider", FORMATS)
@pytest.mark.parametrize(("case", "why"), [
    ("malformed", "invalid JSONL record"),
    ("unknown_record", "unknown"),
    ("no_calls", "no tool calls"),
    ("cut", "final"),
    ("partial_line", "incomplete JSONL record"),
])
def test_transcript_violations(provider, case, why, tmp_path, monkeypatch, capsys):
    tools = [] if case == "no_calls" else [shell(provider, "cat a")]
    if case == "unknown_record":
        tools.append({"type": "tool_call_v2", "payload": {"name": "other"}})
    rows = conversation(provider, tools)
    if case == "cut":
        del rows[-1 if provider == "gemini" else -2:]
    path = transcript(tmp_path, provider, rows)
    if case in ("malformed", "partial_line"):
        with path.open("a") as log:
            log.write("{\n" if case == "malformed" else '{ "type":')
    code, output = audit(path, provider, monkeypatch, capsys)
    assert code == 1
    assert why in output


def test_codex_requires_turn_completion(tmp_path, monkeypatch, capsys):
    rows = conversation("codex", [shell("codex", "cat a")])
    path = transcript(tmp_path, "codex", rows[:-1])
    code, output = audit(path, "codex", monkeypatch, capsys)
    assert code == 1
    assert "task_complete" in output


def codex_command_effect(command):
    return codex_record("event_msg", type="item_completed", item={
        "type": "CommandExecution", "command": ["/bin/bash", "-lc", command], "cwd": f"file://{DEST}",
    })


def test_codex_command_effect_uses_turn_cwd(tmp_path, monkeypatch, capsys):
    rows = conversation("codex", [
        codex_tool("exec_command", {"cmd": "cat a"}), codex_command_effect("cat a"),
    ])
    path = transcript(tmp_path, "codex", rows)
    code, output = audit(path, "codex", monkeypatch, capsys)
    assert code == 0
    assert 'calls: {"Bash": 1}' in output


def test_codex_refuses_execution_without_matching_request(tmp_path, monkeypatch, capsys):
    rows = conversation("codex", [shell("codex", "cat a"), codex_command_effect("cat /other/a")])
    path = transcript(tmp_path, "codex", rows)
    code, output = audit(path, "codex", monkeypatch, capsys)
    assert code == 1
    assert "has no matching tool request" in output


def test_codex_refuses_dynamic_exec(tmp_path, monkeypatch, capsys):
    tool = codex_tool("exec", 'text(await tools.exec_command({cmd: loadCommand()}))', custom=True)
    path = transcript(tmp_path, "codex", conversation("codex", [tool]))
    code, output = audit(path, "codex", monkeypatch, capsys)
    assert code == 1
    assert "transcript" in output


def test_codex_checks_patch_move_destination(tmp_path, monkeypatch, capsys):
    diff = f"*** Begin Patch\n*** Update File: {WRITE_PATH}\n*** Move to: /other/a\n@@\n-a\n+b\n*** End Patch"
    path = transcript(tmp_path, "codex", conversation("codex", [codex_tool("apply_patch", diff, custom=True)]))
    code, output = audit(path, "codex", monkeypatch, capsys)
    assert code == 1
    assert "path /other/a" in output


def test_codex_refuses_t3_event_projection(tmp_path, monkeypatch, capsys):
    path = tmp_path / "events.worker.log"
    path.write_text('[2026-12-15T00:00:00Z] NTIVE: {"provider":"codex"}\n')
    code, output = audit(path, "codex", monkeypatch, capsys)
    assert code == 1
    assert "lacks the original tool requests" in output


def test_gemini_refuses_prefix_ending_at_intermediate_text(tmp_path, monkeypatch, capsys):
    interim = {"type": "PLANNER_RESPONSE", "status": "DONE", "content": "Still working"}
    rows = conversation("gemini", [shell("gemini", "cat a"), interim, shell("gemini", "cat b")])
    path = transcript(tmp_path, "gemini", rows)
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:3]))
    code, output = audit(path, "gemini", monkeypatch, capsys)
    assert code == 1
    assert "differs from them" in output


def test_gemini_requires_explicit_cd(tmp_path, monkeypatch, capsys):
    tool = gemini_tool("run_command", {"CommandLine": "cat a"})
    path = transcript(tmp_path, "gemini", conversation("gemini", [tool]))
    code, output = audit(path, "gemini", monkeypatch, capsys)
    assert code == 1
    assert "does not start with cd DEST" in output


@pytest.mark.parametrize("provider", FORMATS)
@pytest.mark.parametrize("command", [
    "cat ../other/a.txt", f"cat {DEST}/../other/a.txt", "cd .. && ls", "cat ~/notes", "cat $HOME/a", "cd && ls",
    "cd / && ls", "python3 -c 'from pathlib import Path; print(Path.home())'",
])
def test_ways_out_without_an_absolute_path(provider, command, tmp_path, monkeypatch, capsys):
    path = transcript(tmp_path, provider, conversation(provider, [shell(provider, command)]))
    code, output = audit(path, provider, monkeypatch, capsys)
    assert code == 1
    assert "may leave DEST" in output


@pytest.mark.parametrize("command", [
    "grep -n 'from ..grammar import draw' a.py", "ls a..b", "echo wait ...", "cd out && ls",
])
def test_harmless_dots_pass(command, tmp_path, monkeypatch, capsys):
    path = transcript(tmp_path, "claude", conversation("claude", [shell("claude", command)]))
    assert audit(path, "claude", monkeypatch, capsys)[0] == 0


def test_read_path_is_normalised(tmp_path, monkeypatch, capsys):
    row = claude_tool("Read", {"file_path": f"{DEST}/../other/a.txt"})
    assert audit(transcript(tmp_path, "claude", conversation("claude", [row])), "claude", monkeypatch, capsys)[0] == 1


@pytest.mark.parametrize(("args", "code"), [
    ({"Action": "status", "TaskId": "t"}, 0), ({"Action": "kill", "TaskId": "t"}, 0),
    ({"Action": "send_input", "TaskId": "t", "Input": "cat /etc/hosts"}, 1), ({"Action": "status", "Input": "x"}, 1),
])
def test_gemini_may_only_watch_or_stop_its_jobs(args, code, tmp_path, monkeypatch, capsys):
    rows = conversation("gemini", [gemini_tool("manage_task", args)])
    assert audit(transcript(tmp_path, "gemini", rows), "gemini", monkeypatch, capsys)[0] == code
