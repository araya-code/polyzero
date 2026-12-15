#!/usr/bin/env python3
"""Facts about every running task, for the 30-minute watcher (docs/DELEGATION.md, "Watcher"). Costs no tokens by itself.

For each worker folder: newest file change, edited files, its python jobs and the CPU time they used since the last
check. Verdicts: ACTIVE (files changed or CPU used since the last check), QUIET (neither, for less than 30 min; a model
may be thinking), STALLED (neither for 30 min or more). Never walks into targets/ (held-out) and never reads file content.
Usage: progress.py [--state out/ops/progress.json]   (the state file is how two checks are compared)
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

HOME = Path.home()
ROOT = Path(__file__).resolve().parents[2]
SKIP = {".git", "targets", "target", "__pycache__", ".pytest_cache", "node_modules"}
STALL_S, RECENT_S = 1800, 6 * 3600


def folders():
    found = [p for pat in (".t3/worktrees/polyzero-m2/*", "pz-task-*", "gen-writer-*") for p in HOME.glob(pat)]
    return sorted(p for p in found if p.is_dir())


def newest(folder):
    """(mtime, relative path) of the newest file; mtime only."""
    best = (0.0, "")
    for base, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in SKIP]
        for f in files:
            p = os.path.join(base, f)
            try:
                best = max(best, (os.lstat(p).st_mtime, os.path.relpath(p, folder)))
            except OSError:
                pass
    return best


def jobs():
    """Python processes: {pid: (cwd, cpu seconds, age seconds, command)}."""
    tick, up, out = os.sysconf("SC_CLK_TCK"), float(Path("/proc/uptime").read_text().split()[0]), {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            if "python" not in cmd.split(" ")[0]:
                continue
            stat = (d / "stat").read_text().rsplit(")", 1)[1].split()
            cwd = os.readlink(d / "cwd")
        except (OSError, IndexError):
            continue
        out[d.name] = (cwd, (int(stat[11]) + int(stat[12])) / tick, up - int(stat[19]) / tick, " ".join(cmd.split())[:160])
    return out


def verdict(changed_at, cpu_used, last_active, now):
    """-> (verdict, last active time)."""
    active = max(changed_at, last_active)
    if cpu_used >= 1.0:
        active = now
    quiet = now - active
    return ("STALLED" if quiet >= STALL_S else "ACTIVE" if cpu_used >= 1.0 or quiet < 300 else "QUIET"), active


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default=str(ROOT / "out/ops/progress.json"))
    a = ap.parse_args()
    state = Path(a.state)
    old = json.loads(state.read_text()) if state.exists() else {}
    now, procs, new = time.time(), jobs(), {}
    print(f"progress check {time.strftime('%d %b %H:%M')}, last one "
          f"{round((now - old['at']) / 60)} min ago" if old.get("at") else "progress check: first one")
    print("load", Path("/proc/loadavg").read_text().split()[0], "of", os.cpu_count(), "threads")
    for folder in folders():
        mine = {p: j for p, j in procs.items() if j[0] == str(folder) or j[0].startswith(str(folder) + "/")}
        at, name = newest(folder)
        if not mine and now - at > RECENT_S:
            continue
        was = old.get("tasks", {}).get(str(folder), {})
        cpu = sum(max(0.0, j[1] - was.get("cpu", {}).get(p, 0.0)) for p, j in mine.items())
        v, active = verdict(at, cpu, was.get("active", 0.0), now)
        new[str(folder)] = {"active": active, "cpu": {p: j[1] for p, j in mine.items()}}
        print(f"\n[{v}] {folder}\n  newest file {round((now - at) / 60)} min ago: {name}")
        if (folder / ".git").exists():
            r = subprocess.run(["git", "-C", str(folder), "status", "--short", "-b"], capture_output=True, text=True)
            lines = r.stdout.splitlines()
            print(f"  branch {lines[0][3:] if lines else '?'}; {len(lines) - 1} edited: "
                  + ", ".join(x[3:] for x in lines[1:9]))
        print(f"  python jobs {len(mine)}, CPU used since the last check {cpu:.0f} s")
        for p, j in sorted(mine.items(), key=lambda kv: -kv[1][2])[:4]:
            print(f"    pid {p} age {round(j[2] / 60)} min: {j[3]}")
    if not new:
        print("\nno worker folder changed in the last 6 hours")
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps({"at": now, "tasks": new}))


if __name__ == "__main__":
    main()
