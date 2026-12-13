"""The Claude Code guard .claude/hooks/no_pgrep_wait.py (13 Dec 2026): it denies wait loops that poll with
`pgrep -f` (they match their own shell and never end) and allows everything else."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / ".claude" / "hooks" / "no_pgrep_wait.py"
P = "pg" + "rep"  # split so this file's own text never looks like the pattern to anything scanning it


def denied(cmd):
    r = subprocess.run([sys.executable, str(HOOK)], input=json.dumps({"tool_name": "Bash", "tool_input": {"command": cmd}}),
                       capture_output=True, text=True, check=True)
    return bool(r.stdout.strip()) and json.loads(r.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"


@pytest.mark.parametrize("cmd", [
    f'until ! {P} -f "linux16_check" >/dev/null; do sleep 15; done',
    f"while {P} -af lifted_build >/dev/null; do sleep 5; done",
    f"until [ -z \"$({P} -f x)\" ]; do sleep 5; done; echo end",
])
def test_denies_self_matching_wait_loops(cmd):
    assert denied(cmd)


@pytest.mark.parametrize("cmd", [
    f"P=$({P} -f run.sh | head -1); while kill -0 $P; do sleep 30; done",
    f"while read a; do echo $a; done < f; RP=$({P} -f x | head -1)",
    f"{P} -af lifted_build",
    "ls",
])
def test_allows_pid_waits_and_plain_commands(cmd):
    assert not denied(cmd)
