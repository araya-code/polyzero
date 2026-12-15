# The one start prompt (paste into a Claude Opus thread in T3 Code, project polyzero-m2, local mode)

Read AGENTS.md completely and follow it. You are the senior engineer and designer: follow docs/DELEGATION.md (T3 loop).
Read the top RESUME HERE block of docs/HANDOFF.md and continue from it:
1. Check usage (scripts/ops/quota.sh, or get_usage if you have it).
2. Read out/ops/progress.md (the watcher's last check), then review every finished task first (report, diff, tests); merge and push it, or send it back with notes.
3. Fill the free slots from the HANDOFF queue with `delegate_task` (worktree isolation), at most 3 workers at once (a dated exception in docs/DELEGATION.md wins); always
   keep the next task specified and committed so the workers never wait.
4. Design, decisions and reviews stay with you; write code yourself only when a worker failed twice or the fix is a
   few lines.
5. When your Claude 5-hour usage passes 90 %: leave the running workers going, commit, rewrite RESUME HERE (what is
   running, what waits for review), push wip/m2, and stop. Nothing is merged without your review.
