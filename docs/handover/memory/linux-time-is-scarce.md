---
name: linux-time-is-scarce
description: "Native Linux sessions are short (Arjun goes back to Windows for game work): never leave the machine idle; check long runs every 30 min"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 502a61a6-6e2a-4f33-b2af-25619f85fc97
  modified: 2026-12-13T06:18:44.161Z
---

On 13 Dec 2026 a wait loop of mine (`until ! pgrep -f NAME`) matched its own bash command line and hung for ~3 h while the builds had finished; the PC sat idle. Arjun: "don't waste time when you are on Linux, I go to Windows for my work; check every half hour that the process is going right; work efficiently, I have to make my game too."

**Why:** Linux machine time is limited and shared with Arjun's game work; an idle hour is a lost hour.

**How to apply:** wait on PIDs (`while kill -0 $PID`), never `pgrep -f` on a pattern that appears in the waiting command; chain the next run to start automatically when the previous ends; keep a 30-min heartbeat check (background `sleep 1800` + status) on any long run and act on it; queue independent work instead of idling. Enforced by a project PreToolUse hook (`.claude/hooks/no_pgrep_wait.py`, registered in `.claude/settings.json`) that denies `pgrep -f`/`pkill -f` inside until/while loops. See [[autonomous-when-away]].
