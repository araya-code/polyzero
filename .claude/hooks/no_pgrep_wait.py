#!/usr/bin/env python3
"""PreToolUse(Bash) guard: refuse wait loops that poll with `pgrep -f` / `pkill -0 -f`.
`pgrep -f PATTERN` also matches the shell running the loop (its command line contains PATTERN),
so the loop never ends. On 13 Dec 2026 this left the Linux box idle ~3 h. Wait by PID instead."""
import json
import re
import sys

cmd = (json.load(sys.stdin).get("tool_input") or {}).get("command", "")
SELF = re.compile(r"\bp(grep|kill)\b[^|;&\n]*\s-[a-zA-Z0-9]*f")
# only a pgrep -f INSIDE a loop (after until/while) re-runs while the loop's own shell exists
def body(m):  # the loop condition + body: from the keyword to its first `done`
    end = re.search(r"\bdone\b", cmd[m.end():])
    return cmd[m.end(): m.end() + end.start()] if end else cmd[m.end():]


bad = any(SELF.search(body(m)) for m in re.finditer(r"\b(until|while)\b", cmd))
if bad:
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": (
            "Blocked: a wait loop polling with `pgrep -f`/`pkill -f` matches its own shell and never ends "
            "(cost ~3 h idle on 13 Dec). Capture the PID when you start the job (`cmd & echo $! > pidfile`, "
            "or `P=$(pgrep -f PATTERN | head -1)` OUTSIDE any loop) and wait with `while kill -0 $P 2>/dev/null; "
            "do sleep 30; done`, run in the background so the task panel tracks it."),
    }}))
