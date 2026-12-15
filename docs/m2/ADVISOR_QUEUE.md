# Advisor queue

Open questions for the advisor (protocol: docs/MODEL_ROTATION.md, "Decisions without the advisor").
Entry format: `## Q<n> (date, model) — title` / question / options / evidence / recommendation / `Ruling:` line
(`PROVISIONAL (<model>)` or `FINAL (Claude Opus + advisor)`).

## Q1 (15 Dec 2026, Claude Opus 5.5) — bad canaries in the real dataset
D53 R5 needs canaries in both directions (good + bad). The smoke dataset had no bad rows (trainer flag
--canaries-smoke-good-only exists for smoke only). When the real dataset is built: count bad canaries per family; if any
family has none, decide how to get them (options: synthetic one-token corruptions per family, or accept good-only for
that family with a reason). Recommendation: synthetic corruptions. Ruling: FINAL (Claude Opus 5.5, 15 Dec 20:30): **synthetic corruptions, for every
family, and no good-only exception.** Natural bad rows stay first choice (they are real generator failures), but their
number depends on how good the generators are, so better generators would silently weaken R5. Rule, fixed before any real
dataset: each family gets 16 bad canaries over at least 4 distinct gate reasons; natural ones fill at most half; the
rest come from named, deterministic corruptions of that family's good-canary programs (one corruption = one targeted gate),
evaluated by the same `_evaluate` path. A family that cannot reach 16 / 4 stops `candidates`. Same raw-hash exclusion as
natural ones. Task: docs/m2/tasks/canary_corrupt.md.
