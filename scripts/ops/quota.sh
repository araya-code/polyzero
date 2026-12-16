#!/usr/bin/env bash
# Usage left per account, for choosing workers. Gemini account 1 is also live (agy usage); all four come from T3 Code's
# cache (time shown: it refreshes while T3 Code is open). Inside Claude Code the live number is the get_usage tool.
python3 - <<'PY'
import datetime, json, pathlib
for name in ("claudeAgent", "codex", "antigravity", "antigravity_2"):
    p = pathlib.Path.home() / f".t3/caches/{name}.json"
    try:
        d = json.loads(p.read_text())
    except Exception as e:
        print(f"{name}: unavailable ({e.__class__.__name__})"); continue
    u = d.get("usageLimits", {})
    def back(w):
        try:
            t = datetime.datetime.fromisoformat(w["resetsAt"].replace("Z", "+00:00")).astimezone()
            days = (t - datetime.datetime.now().astimezone()).total_seconds() / 86400
            pace = f", {(100 - w.get('usedPercent', 0)) / days:.0f}% a day left" if w.get("kind") == "weekly" and days > 1 else ""
            return f" (back {t:%d %b %H:%M}{pace})"
        except Exception:
            return ""
    ws = ", ".join(f"{w.get('label')} {round(w.get('usedPercent', 0))}% used{back(w)}" for w in u.get("windows", []))
    print(f"{name}: {ws or 'no data'} (checked {u.get('checkedAt', '?')})")
PY
echo "gemini account 1 (live):"; timeout 60 "$HOME/.gemini/bin/agy" usage 2>&1 | sed 's/^/  /'
