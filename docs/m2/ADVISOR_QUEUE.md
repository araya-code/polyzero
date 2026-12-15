# Advisor queue

Open questions for the advisor (protocol: docs/MODEL_ROTATION.md, "Decisions without the advisor").
Entry format: `## Q<n> (date, model) — title` / question / options / evidence / recommendation / `Ruling:` line
(`PROVISIONAL (<model>)` or `FINAL (Claude Opus + advisor)`).

## Q1 (15 Dec 2026, Claude Opus 5.5) — bad canaries in the real dataset
D53 R5 needs canaries in both directions (good + bad). The smoke dataset had no bad rows (trainer flag
--canaries-smoke-good-only exists for smoke only). When the real dataset is built: count bad canaries per family; if any
family has none, decide how to get them (options: synthetic one-token corruptions per family, or accept good-only for
that family with a reason). Recommendation: synthetic corruptions. Ruling: (open)
