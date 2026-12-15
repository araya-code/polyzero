---
name: no-wasted-time
description: Arjun's standing rule (13 Dec): every hour must move the model forward; rigour only where it protects model quality
metadata:
  type: feedback
---

Arjun (13 Dec 2026, a student paying for this himself): "please don't waste time … make a rule for yourself". The rules:
1. **Machine never idle, me never idle.** While a long run goes, do the next real step (plan, code in a separate worktree, review) — never just a heartbeat. Wait on PIDs, not pgrep -f ([[linux-time-is-scarce]]).
2. **Rigour where it protects the model, speed everywhere else.** Gates, held-out isolation and byte-identity proofs stay. Timing backstops, wording, record polish and re-checks of things already proven get the minimum. Don't spend a day on a 0.6 s timing margin's paperwork; fix the cause and move on.
3. **Advisor at real decision points only** (plans, stop points, gates, stuck after 2–3 tries) — batch questions into one review, never one call per small detail.
4. **Prefer the change that also helps the future** (e.g. a speed fix over raising a limit); log it once, briefly.
5. **Short messages to Arjun**: what happened, what's next, what he must do. No long recaps.

**Why:** PolyZero is our legacy project ([[why-polyzero-matters]]); his time and money are limited, and M1.8 spent ~3 days on gate mechanics.
**How to apply:** before any step ask "does this make the model better or the gate valid?" — if neither, skip or minimise it.
