#!/usr/bin/env bash
# Usage left per account, for choosing workers. Gemini is live (agy usage); Claude and Codex come from T3 Code's
# cache (time shown: it refreshes while T3 Code is open). Inside Claude Code the live number is the get_usage tool.
python3 - <<'PY'
import json, pathlib
for name in ("claudeAgent", "codex"):
    p = pathlib.Path.home() / f".t3/caches/{name}.json"
    try:
        d = json.loads(p.read_text())
    except Exception as e:
        print(f"{name}: unavailable ({e.__class__.__name__})"); continue
    u = d.get("usageLimits", {})
    ws = ", ".join(f"{w.get('label')} {round(w.get('usedPercent', 0))}% used" for w in u.get("windows", []))
    print(f"{name}: {ws or 'no data'} (checked {u.get('checkedAt', '?')})")
PY
echo "gemini (live):"; timeout 60 "$HOME/.gemini/bin/agy" usage 2>&1 | sed 's/^/  /'
