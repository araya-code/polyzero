"""M2 step 6 (advisor 15 Dec, item 8): mechanical audit of a writer subagent's tool log (its JSONL transcript).
Every tool call must stay inside the writer's export DEST:
  Bash: starts with `cd DEST && `; no absolute path outside DEST except the allowed executables and system paths;
        no git / web tools; every call of the venv python carries PYTHONPATH=DEST;
  Read / Write / Edit / NotebookEdit: file_path under DEST; Glob / Grep: an explicit path under DEST and no absolute
        pattern outside it; writes only to the writer's write paths;
  no WebFetch / WebSearch / Agent / other tools.
Prints counts and every violation (the offending call, cut to 300 chars). Exit 1 on any violation.
Usage: gen_writer_audit.py TRANSCRIPT.jsonl DEST SLUG
"""
import json
import re
import sys
from pathlib import Path

PY = "/home/arjun/polyzero/.venv/bin/python"
BLENDER = "/home/arjun/polyzero/tools/blender/blender"
SYSTEM = ("/dev/null", "/usr/bin/", "/bin/", "/usr/lib/", "/proc/cpuinfo", "/proc/loadavg")
PATH_RE = re.compile(r"(?<![\w.$-])(/[A-Za-z0-9_.+\-/]+)")
BANNED = re.compile(r"(^|[\s;&|(])(git|curl|wget|ssh|scp)(\s|$)")


def calls(path):
    for line in Path(path).read_text().splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        msg = e.get("message") or {}
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            for c in content:
                if isinstance(c, dict) and c.get("type") == "tool_use":
                    yield c.get("name"), c.get("input") or {}


def under(p, dest):
    return p == dest or p.startswith(dest + "/")


def main():
    tr, dest, slug = sys.argv[1], sys.argv[2].rstrip("/"), sys.argv[3]
    writes = (f"{dest}/polyzero/gen/kinds/", f"{dest}/polyzero/gen/parts_{slug}.py", f"{dest}/tests/test_gen_{slug}.py",
              f"{dest}/out/gen_{slug}/")
    bad, n = [], {}
    for name, inp in calls(tr):
        n[name] = n.get(name, 0) + 1
        why = []
        if name == "Bash":
            cmd = inp.get("command", "")
            if not cmd.lstrip().startswith(f"cd {dest} &&") and not cmd.lstrip().startswith(f"cd {dest}/"):
                why.append("does not start with cd DEST")
            for p in PATH_RE.findall(cmd):
                if not (under(p, dest) or p in (PY, BLENDER) or p.startswith(SYSTEM)):
                    why.append(f"path {p}")
            if BANNED.search(cmd):
                why.append("banned command")
            if PY in cmd and f"PYTHONPATH={dest}" not in cmd:
                why.append("python without PYTHONPATH=DEST")
        elif name in ("Read", "Write", "Edit", "NotebookEdit"):
            p = inp.get("file_path") or inp.get("notebook_path") or ""
            if not under(p, dest):
                why.append(f"path {p}")
            if name != "Read" and not any(p.startswith(w) or p == w for w in writes):
                why.append(f"write outside the write paths: {p}")
        elif name in ("Glob", "Grep"):
            p = inp.get("path") or ""
            if not under(p, dest):
                why.append(f"path {p!r}")
            pat = inp.get("pattern", "")
            if pat.startswith("/") and not under(pat, dest):
                why.append(f"pattern {pat}")
        elif name in ("TodoWrite", "SubagentHandback", "mcp__ccd_turn__update_plan"):
            pass
        else:
            why.append(f"tool {name} not allowed")
        if why:
            bad.append((name, sorted(set(why)), json.dumps(inp)[:300]))
    print("calls:", json.dumps(n, sort_keys=True))
    print("violations:", len(bad))
    for b in bad:
        print(" ", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
