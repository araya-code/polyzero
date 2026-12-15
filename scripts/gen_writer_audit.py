r"""M2 step 6 (advisor 15 Dec, item 8): mechanical audit of a writer subagent's tool log (its JSONL transcript).
Every tool call must stay inside the writer's export DEST:
  Bash: starts with `cd DEST && `; no absolute path outside DEST except the allowed executables and system paths;
        no `..` path part, home folder or bare cd; no git / web tools; every call of the venv python carries PYTHONPATH=DEST;
  Read / Write / Edit / NotebookEdit: file_path under DEST; Glob / Grep: an explicit path under DEST and no absolute
        pattern outside it; writes only to the writer's write paths;
  no WebFetch / WebSearch / Agent / other tools.
Prints counts and every violation (the offending call, cut to 300 chars). Exit 1 on any violation.
Usage: gen_writer_audit.py [--format claude|codex|gemini] TRANSCRIPT.jsonl DEST SLUG

Claude (default), ~/.claude/projects/<project>/*.jsonl:
  {"type":"assistant","message":{"content":[{"type":"tool_use","name":"Read","input":{"file_path":"/export/a"}}]}}
  Ends with assistant text with stop_reason end_turn or stop_sequence. API request blobs may repeat calls.
Codex, ~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl:
  {"type":"response_item","payload":{"type":"custom_tool_call","name":"exec",
   "input":"text(await tools.exec_command({cmd:\"cat a\",workdir:\"/export\"}))"}}
  Only literal exec_command/apply_patch wrappers can be decoded without executing JavaScript.
  A final_answer and the same turn's task_complete are required. T3's
  ~/.t3/userdata/logs/provider/events.<thread>.log has NTIVE protocol rows such as
  event.payload.method=item/completed with params.item.command/cwd or params.item.changes[].path.
  This projection lacks the original nested tool requests and is refused.
Gemini (Antigravity), ~/.t3/userdata/providers/antigravity/<provider>/antigravity-acp/brain/<session>/
  .system_generated/logs/transcript_full.jsonl, with its original chunks/transcript_full/*.jsonl:
  {"type":"PLANNER_RESPONSE","status":"DONE","step_index":1,
   "tool_calls":[{"name":"read_file","args":{"Path":"/export/a"}}]}
  run_command records CommandLine but no working directory, so commands must explicitly cd.
  DONE planner text is also used for intermediate messages. Compare the full transcript to its
  provider chunks to reject a prefix ending in one of those messages.
"""
import argparse
import json
import posixpath
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

PY = "/home/arjun/polyzero/.venv/bin/python"
BLENDER = "/home/arjun/polyzero/tools/blender/blender"
SYSTEM = ("/dev/null", "/usr/bin/", "/bin/", "/usr/lib/", "/proc/cpuinfo", "/proc/loadavg")
PATH_RE = re.compile(r"(?<![\w.$-])(/[A-Za-z0-9_.+\-/]+)")
BANNED = re.compile(r"(^|[\s;&|(])(git|curl|wget|ssh|scp)(\s|$)")
# Ways out of DEST that hold no absolute path: a `..` path part, the home folder, `cd` to nowhere, `-` or `/`.
ESCAPE = re.compile(r"""(?<![\w.])\.\.(?=$|[/\s'"`;&|)])|(?<![^\s'"`=(:])~(?=$|[/\s'"`;&|)\w])|\$\{?HOME\b|expanduser|"""
                    r"""Path\.home|\bcd\s*(?:/|-)?\s*(?:$|[;&|\n])""")


class TranscriptError(ValueError):
    pass


def obj(value):
    if not isinstance(value, dict):
        raise TranscriptError("expected an object")
    return value


def string(value):
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise TranscriptError("expected a nonempty string")
    return value


def array(value):
    if not isinstance(value, list):
        raise TranscriptError("expected a list")
    return value


def no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise TranscriptError(f"duplicate key {key!r}")
        result[key] = value
    return result


JSON = json.JSONDecoder(object_pairs_hook=no_duplicate_keys)


def records(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.endswith("\n"):
                raise TranscriptError(f"line {number}: incomplete JSONL record")
            try:
                yield obj(JSON.decode(line))
            except (ValueError, RecursionError) as exc:
                if "] NTIVE: " in line:
                    raise TranscriptError("T3 provider event trace lacks the original tool requests") from exc
                raise TranscriptError(f"line {number}: invalid JSONL record: {exc}") from exc


CLAUDE_METADATA = {
    "api-request", "api-request-route", "api-request-shape", "atis-latch", "attachment", "cost-state",
    "custom-title", "data-flow-records", "file-history-snapshot", "last-prompt", "mode",
    "queue-operation", "session-owner", "system", "tools-used",
}
CLAUDE_CONTENT = {"document", "image", "redacted_thinking", "text", "thinking", "tool_addition", "tool_result"}


def claude_calls(path):
    complete = False
    for record in records(path):
        kind = record.get("type")
        if kind in CLAUDE_METADATA:
            if "message" in record:
                raise TranscriptError(f"unexpected message in Claude {kind}")
            continue
        if kind not in ("assistant", "user", "api-request-blob"):
            raise TranscriptError(f"unknown Claude record type {kind!r}")
        message = obj(record.get("message"))
        content = message.get("content")
        has_text = isinstance(content, str) and bool(content.strip())
        has_call = False
        if isinstance(content, list):
            for value in content:
                block = obj(value)
                block_type = block.get("type")
                if block_type == "tool_use":
                    has_call = True
                    yield string(block.get("name")), obj(block.get("input"))
                elif block_type not in CLAUDE_CONTENT:
                    raise TranscriptError(f"unknown Claude content block {block_type!r}")
                elif block_type == "text":
                    has_text |= isinstance(block.get("text"), str) and bool(block["text"].strip())
        elif content is not None and not isinstance(content, str):
            raise TranscriptError("invalid Claude message content")
        if kind != "api-request-blob":
            complete = (
                kind == "assistant" and message.get("role") == "assistant" and has_text and not has_call
                and message.get("stop_reason") in ("end_turn", "stop_sequence")
            )
    if not complete:
        raise TranscriptError("missing Claude final assistant message")


CODEX_METADATA = {"thread_settings_applied", "token_count"}
CODEX_ITEMS = {"AgentMessage", "CommandExecution", "FileChange", "Reasoning", "UserMessage"}
CODEX_RECORDS = {"session_meta", "token_usage_record", "turn_context", "world_state"}
CODEX_CONTENT = {"input_text", "input_image", "output_text"}
CODEX_WRAPPER = re.compile(
    r"(?:[ \t]*// @exec:[^\r\n\u2028\u2029]*\r?\n)?"
    r"\s*text\(\s*await\s+tools\.(exec_command|apply_patch)\((.*)\)\s*\)\s*;?\s*",
    re.DOTALL,
)
JS_KEY = re.compile(r'\s*(?:"([a-z_]+)"|([a-z_]+))\s*:\s*')


def literal_options(source):
    """Decode just an object of literal values, with the JS spelling of bare keys."""
    source = source.strip()
    if not source.startswith("{") or not source.endswith("}"):
        raise TranscriptError("Codex exec_command needs a literal options object")
    remaining = source[1:-1].strip()
    pairs = []
    while remaining:
        key = JS_KEY.match(remaining)
        if key is None:
            raise TranscriptError("unsupported Codex exec_command option")
        value, end = JSON.raw_decode(remaining, key.end())
        pairs.append((key[1] or key[2], value))
        remaining = remaining[end:].strip()
        if remaining and not remaining.startswith(","):
            raise TranscriptError("expected a comma after literal Codex option")
        remaining = remaining[1:].strip()
    return no_duplicate_keys(pairs)


def patch_calls(patch, cwd):
    lines = string(patch).strip("\n").split("\n")
    if lines[0] != "*** Begin Patch" or lines[-1] != "*** End Patch":
        raise TranscriptError("expected a complete Codex patch")
    path_count = 0
    for line in lines[1:-1]:
        header = re.fullmatch(r"\*\*\* (?:Add File|Delete File|Update File|Move to): (.+)", line)
        if header:
            target = string(header[1])
            if not target.startswith("/") and cwd is None:
                raise TranscriptError("relative Codex patch path has no working directory")
            target = posixpath.normpath(posixpath.join(cwd or "/", target))
            path_count += 1
            yield "Edit", {"file_path": target}
        elif line != "*** End of File" and (
            line.lstrip().startswith("***") or not line.startswith(("+", "-", " ", "@"))
        ):
            raise TranscriptError("unknown Codex patch directive")
    if not path_count:
        raise TranscriptError("Codex patch has no file paths")


def shell_input(command, cwd):
    command = string(command)
    if cwd is not None:
        cwd = string(cwd)
        if not re.fullmatch(r"/[A-Za-z0-9_.+/-]+", cwd):
            raise TranscriptError("unsupported shell working directory")
        command = f"cd {posixpath.normpath(cwd)} && {command}"
    return {"command": command}


def codex_tool(payload, cwd):
    name = string(payload.get("name"))
    kind = payload["type"]
    if kind == "custom_tool_call" and name == "exec":
        wrapped = CODEX_WRAPPER.fullmatch(string(payload.get("input")))
        if wrapped is None:
            raise TranscriptError("unsupported Codex exec wrapper")
        name, source = wrapped.groups()
        if name == "exec_command":
            args = literal_options(source)
        else:
            args = JSON.decode(source.strip())
    elif kind == "function_call":
        args = obj(JSON.decode(string(payload.get("arguments"))))
    else:
        args = payload.get("input")

    if name == "exec_command":
        args = obj(args)
        allowed = {"cmd", "workdir", "max_output_tokens", "yield_time_ms", "tty", "login"}
        if args.keys() - allowed:
            raise TranscriptError("unsupported Codex exec_command options")
        workdir = string(args["workdir"]) if "workdir" in args else cwd
        yield "Bash", shell_input(args.get("cmd"), workdir)
    elif name == "apply_patch":
        yield from patch_calls(args, cwd)
    else:
        yield f"codex/{name}", {"request": args}


def codex_final_message(payload):
    has_text = False
    for value in array(payload.get("content")):
        block = obj(value)
        kind = block.get("type")
        if kind not in CODEX_CONTENT:
            raise TranscriptError(f"unknown Codex content block {kind!r}")
        if kind == "output_text":
            has_text |= isinstance(block.get("text"), str) and bool(block["text"].strip())
    return (
        payload.get("role") == "assistant" and payload.get("phase") == "final_answer"
        and payload.get("status") == "completed" and has_text
    )


def codex_effects(item):
    """Read the execution mirror and verify it has an original, auditable request."""
    if item["type"] == "CommandExecution":
        command = array(item.get("command"))
        if len(command) != 3 or command[0] not in ("/bin/bash", "/usr/bin/bash") or command[1] not in ("-c", "-lc"):
            raise TranscriptError("unsupported Codex command execution")
        cwd = string(item.get("cwd"))
        if cwd.startswith("file:"):
            url = urlsplit(cwd)
            if url.netloc or url.query or url.fragment:
                raise TranscriptError("unsupported Codex command execution cwd")
            cwd = unquote(url.path, errors="strict")
        yield "Bash", shell_input(command[2], cwd)["command"]
    elif item["type"] == "FileChange":
        for path, change in obj(item.get("changes")).items():
            change = obj(change)
            if change.get("type") not in ("add", "delete", "update") or not path.startswith("/"):
                raise TranscriptError("unknown Codex file change")
            yield "Edit", posixpath.normpath(path)
            if change.get("move_path") is not None:
                move = string(change["move_path"])
                if not move.startswith("/"):
                    raise TranscriptError("relative move in Codex execution mirror")
                yield "Edit", posixpath.normpath(move)


def codex_calls(path):
    cwd = turn = None
    final = complete = False
    requests = Counter()
    for record in records(path):
        kind = record.get("type")
        payload = obj(record.get("payload"))
        if kind == "event_msg":
            event = payload.get("type")
            if event == "task_started":
                if turn is not None:
                    raise TranscriptError("previous Codex turn did not complete")
                turn = string(payload.get("turn_id"))
                final = complete = False
                requests.clear()
            elif event == "task_complete":
                if turn is None or payload.get("turn_id") != turn or not final:
                    raise TranscriptError("Codex task completed without its final assistant message")
                turn, complete = None, True
            elif event == "item_completed":
                item = obj(payload.get("item"))
                if item.get("type") not in CODEX_ITEMS:
                    raise TranscriptError(f"unknown Codex completed item {item.get('type')!r}")
                for effect in codex_effects(item):
                    if not requests[effect] or turn is None:
                        raise TranscriptError(f"Codex {item['type']} has no matching tool request")
                    requests[effect] -= 1
            elif event not in CODEX_METADATA:
                raise TranscriptError(f"unknown Codex event {event!r}")
        elif kind == "response_item":
            item_type = payload.get("type")
            if item_type in ("custom_tool_call", "function_call"):
                if turn is None:
                    raise TranscriptError("Codex tool call outside a turn")
                final = False
                for tool, inputs in codex_tool(payload, cwd):
                    if tool == "Bash":
                        requests[tool, inputs["command"]] += 1
                    elif tool == "Edit":
                        requests[tool, inputs["file_path"]] += 1
                    yield tool, inputs
            elif item_type == "message":
                role = payload.get("role")
                if role not in ("assistant", "developer", "system", "user"):
                    raise TranscriptError(f"unknown Codex message role {role!r}")
                is_final = codex_final_message(payload)
                if role in ("assistant", "user"):
                    if turn is None:
                        raise TranscriptError("Codex message outside a turn")
                    final = is_final
            elif item_type not in ("reasoning", "additional_tools", "custom_tool_call_output", "function_call_output"):
                raise TranscriptError(f"unknown Codex response item {item_type!r}")
        elif kind in CODEX_RECORDS:
            if kind in ("session_meta", "turn_context"):
                cwd = string(payload.get("cwd"))
                if not cwd.startswith("/"):
                    raise TranscriptError("Codex working directory is not absolute")
        else:
            raise TranscriptError(f"unknown Codex record type {kind!r}")
    if not complete:
        raise TranscriptError("missing Codex final message or task_complete")


GEMINI_PATH_TOOLS = {
    "read_file": ("Read", {"Path", "StartLine", "EndLine"}),
    "write_file": ("Write", {"Path", "Content", "Overwrite"}),
    "edit_file": ("Edit", {"Path", "Target", "Replacement", "Edits"}),
}
GEMINI_SHELL_OPTIONS = {"CommandLine", "WaitMsBeforeAsync", "NotificationTimeoutSeconds", "IsDaemon", "toolSummary"}


def gemini_chunks_match(path):
    directory = path.parent / "chunks" / "transcript_full"
    chunks = sorted(directory.glob("*.jsonl"))
    if path.name != "transcript_full.jsonl" or not chunks:
        return False
    with path.open("rb") as stream:
        for index, chunk in enumerate(chunks):
            data = chunk.read_bytes()
            if not data or chunk.name != f"{index:08d}.jsonl" or stream.read(len(data)) != data:
                return False
        return not stream.read(1)


def gemini_calls(path):
    complete = False
    for index, record in enumerate(records(path)):
        kind = record.get("type")
        if type(record.get("step_index")) is not int or record["step_index"] != index:
            raise TranscriptError("missing or out-of-order Gemini transcript steps")
        if kind == "PLANNER_RESPONSE" and record.get("status") == "DONE":
            tools = array(record.get("tool_calls", []))
            for value in tools:
                tool = obj(value)
                name = string(tool.get("name"))
                args = obj(tool.get("args"))
                if name == "run_command":
                    if args.keys() - GEMINI_SHELL_OPTIONS:
                        raise TranscriptError("unsupported Gemini run_command options")
                    yield "Bash", shell_input(args.get("CommandLine"), None)
                elif name in GEMINI_PATH_TOOLS:
                    normalized, allowed = GEMINI_PATH_TOOLS[name]
                    if args.keys() - allowed:
                        raise TranscriptError(f"unsupported Gemini {name} options")
                    yield normalized, {"file_path": string(args.get("Path"))}
                else:
                    yield f"gemini/{name}", args
            complete = not tools and isinstance(record.get("content"), str) and bool(record["content"].strip())
        elif kind in ("GENERIC", "SYSTEM_MESSAGE", "USER_INPUT") and "tool_calls" not in record:
            complete = False
        else:
            raise TranscriptError(f"unknown or incomplete Gemini record {kind!r}")
    if not complete:
        raise TranscriptError("missing Gemini final planner message")
    if not gemini_chunks_match(path):
        raise TranscriptError("Gemini transcript is missing its original chunks or differs from them")


READERS = {"claude": claude_calls, "codex": codex_calls, "gemini": gemini_calls}


def calls(path, format="claude"):
    yield from READERS[format](Path(path))


def audit_calls(path, format, violations):
    try:
        yield from calls(path, format)
    except (OSError, ValueError, RecursionError, TypeError) as exc:
        violations.append(("transcript", [str(exc)], ""))


def under(p, dest):
    p = posixpath.normpath(p)
    return p == dest or p.startswith(dest + "/")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--format", choices=READERS, default="claude")
    parser.add_argument("transcript")
    parser.add_argument("dest")
    parser.add_argument("slug")
    args = parser.parse_args()
    dest, slug = args.dest.rstrip("/"), args.slug
    writes = (f"{dest}/polyzero/gen/kinds/", f"{dest}/polyzero/gen/parts_{slug}.py", f"{dest}/tests/test_gen_{slug}.py",
              f"{dest}/out/gen_{slug}/")
    bad, n = [], {}
    for name, inp in audit_calls(args.transcript, args.format, bad):
        n[name] = n.get(name, 0) + 1
        why = []
        if name == "Bash":
            cmd = inp.get("command", "")
            if not isinstance(cmd, str) or "\x00" in cmd:
                bad.append((name, ["invalid command"], json.dumps(inp)[:300]))
                continue
            if not cmd.lstrip().startswith(f"cd {dest} &&") and not cmd.lstrip().startswith(f"cd {dest}/"):
                why.append("does not start with cd DEST")
            for p in PATH_RE.findall(cmd):
                if not (under(p, dest) or p in (PY, BLENDER) or p.startswith(SYSTEM)):
                    why.append(f"path {p}")
            if BANNED.search(cmd):
                why.append("banned command")
            for m in ESCAPE.finditer(cmd):
                why.append(f"may leave DEST: {cmd[max(0, m.start() - 20):m.end() + 20]!r}")
            if PY in cmd and f"PYTHONPATH={dest}" not in cmd:
                why.append("python without PYTHONPATH=DEST")
        elif name in ("Read", "Write", "Edit", "NotebookEdit"):
            p = inp.get("file_path") or inp.get("notebook_path") or ""
            if not isinstance(p, str) or "\x00" in p:
                bad.append((name, ["invalid file path"], json.dumps(inp)[:300]))
                continue
            if not under(p, dest):
                why.append(f"path {p}")
            if name != "Read" and not any(p.startswith(w) or p == w for w in writes):
                why.append(f"write outside the write paths: {p}")
        elif name in ("Glob", "Grep"):
            p = inp.get("path") or ""
            pat = inp.get("pattern", "")
            if not isinstance(p, str) or not isinstance(pat, str) or "\x00" in p + pat:
                bad.append((name, ["invalid search path or pattern"], json.dumps(inp)[:300]))
                continue
            if not under(p, dest):
                why.append(f"path {p!r}")
            if pat.startswith("/") and not under(pat, dest):
                why.append(f"pattern {pat}")
        elif name in ("TodoWrite", "SubagentHandback", "mcp__ccd_turn__update_plan", "gemini/update_steps") or (
            name == "gemini/manage_task" and inp.get("Action") in ("status", "list", "kill")  # its own shell jobs
            and not inp.keys() - {"Action", "TaskId", "toolSummary"}
        ):
            pass
        else:
            why.append(f"tool {name} not allowed")
        if why:
            bad.append((name, sorted(set(why)), json.dumps(inp)[:300]))
    if not n:
        bad.append(("transcript", ["no tool calls"], ""))
    print("calls:", json.dumps(n, sort_keys=True))
    print("violations:", len(bad))
    for b in bad:
        print(" ", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
