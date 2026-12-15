---
name: current-work-location
description: M2 work lives in /home/arjun/polyzero-m2 (wip/m2); full handover in its docs/NEXT_SESSION_PROMPT.md
metadata:
  type: project
---
Since 13 Dec 2026, all M2 work is in the worktree /home/arjun/polyzero-m2 (branch wip/m2), not /home/arjun/polyzero (wip/m1.8, finished). On 15 Dec 2026 Arjun switched Claude accounts. The complete handover (rules, environment, state, next actions) is /home/arjun/polyzero-m2/docs/NEXT_SESSION_PROMPT.md, with a memory copy in docs/handover/memory/.

**Why:** a fresh session started in the wrong folder would miss the current state.
**How to apply:** at session start, read that file first and work in polyzero-m2. See [[rocm-hide-gpu-for-tests]], [[advisor-effort-xhigh]].
