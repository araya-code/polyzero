---
name: autonomy-30min-rule
description: Arjun leaves the PC on for Claude to work all day; if he doesn't reply within 30 min, take the best decision and continue; never stop until he says stop
metadata:
  type: feedback
---

Arjun (14 Dec 2026, going to college): leaves the PC on so Claude keeps working all day. If Claude asks a decision and he doesn't reply within half an hour, Claude takes the best decision itself (advisor first where the project rules require it) and continues. Never stop or go idle until he says stop.

**Why:** he is away for long stretches; turns that end waiting on him waste the machine.
**How to apply:** keep machine jobs queued back to back; don't end turns with questions while work remains; record decisions taken in his absence in DECISIONS/HANDOFF so he can review them. Hard rules still hold: no credentials, he pushes himself, no force-push, H2 isolation. See [[polyzero-rules]].

14 Dec: away until ~4 pm. Detached (nohup) jobs don't show in the app's Background tasks panel and Arjun thought nothing was running: always add a tracked background watcher (run_in_background loop on the PID printing progress) for any detached job, and avoid long foreground waits.
