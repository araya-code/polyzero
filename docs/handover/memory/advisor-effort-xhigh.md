---
name: advisor-effort-xhigh
description: Arjun 14 Dec — every advisor agent call runs at effort "xhigh" (his "extra"), never max
metadata:
  type: feedback
---

Arjun (14 Dec 2026): "make that advisor use extra, not max, extra … whenever you take advice."

**Why:** the advisor gates the decisions that decide model quality; he wants deeper review than the default, but not the costliest level.
**How to apply:** pass `effort: "xhigh"` on every Agent call with subagent_type advisor. Never "max". See [[claude-is-senior]], [[no-capability-compromise]].
