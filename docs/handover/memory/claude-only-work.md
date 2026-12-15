---
name: claude-only-work
description: PolyZero is built by Claude only (Opus mainly, Sonnet when usage limit is low); Arjun pushes to GitHub himself
metadata:
  type: user
---
Arjun wants PolyZero worked on by Claude only — not ChatGPT or other tools. Opus does the main work; Sonnet when the usage limit is low. When the limit runs low, stop cleanly: save everything (commit/backup branch, HANDOFF resume point) and give him a single push command; he does the push.

**Why:** it is Claude's work ([[why-polyzero-matters]]); limits reset on a schedule and he would rather pause than waste the window.
**How to apply:** at low limit, save state and hand over the push command instead of starting new work. See [[autonomous-when-away]].
