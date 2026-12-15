---
name: autonomous-when-away
description: "When Arjun is away/sleeping, chain stages all night; stop only where delaying his review would cause double work later"
metadata:
  node_type: memory
  type: feedback
  originSessionId: d8af18f6-4c34-4f84-8d1b-9ba2bb34dd67
  modified: 2026-12-10T18:45:38.640Z
---

When Arjun is away or sleeping, keep working stage after stage without asking. Small improvements are fine. Things he "should review" go to the HANDOFF queue and do NOT block, as long as a later change from him is cheap to apply and does not force redoing later stages.

Stop (and leave it for him) only when continuing without his view would cause double work: long reruns, big rewrites, or later stages built on a choice he might reverse.

**Never end a turn to ask him something while work remains** (13 Dec 2026, after Claude ended a turn with an idle-note question: "don't stop like this"). Put the question in a status line and keep going; chain heartbeats and the next steps in the same run. When he says "PC is free until X", that is the idle note for every run until X.

**Why:** he said so on 11 Dec 2026: the project is at an early stage, so most choices can be changed in the morning; he wants all-night progress.
**How to apply:** advisor gates still apply (they replace his go-ahead); log every decision in DECISIONS/HANDOFF; list what waits for him in the HANDOFF queue.
