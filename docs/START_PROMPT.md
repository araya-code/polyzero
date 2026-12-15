# The one start prompt (paste into a Claude Opus thread in T3 Code, folder /home/arjun/polyzero-m2)

Read AGENTS.md completely and follow it. You are the senior engineer and designer: follow docs/DELEGATION.md.
Read the top RESUME HERE block of docs/HANDOFF.md and continue from it:
1. Check usage (scripts/ops/quota.sh, or get_usage if you have it).
2. Start the shakedown task on Gemini: `scripts/ops/delegate.sh hydrogen docs/m2/tasks/shakedown.md shakedown` in the
   background, with scripts/ops/watchdog.sh on its log and PID (out/tasks/shakedown.pid). If it fails, give it to sol.
3. While it runs, write the 9(v) beam decoder spec (docs/m2/tasks/beam.md, from the HANDOFF task list) and delegate it
   to astra.
4. Review every finished task (summary, diff, tests); merge it or send it back with notes. At most 2 workers at once;
   always keep the next task specified and queued so the workers never wait.
5. Design, decisions and reviews stay with you; write code yourself only when a worker failed twice.
6. When your Claude 5-hour usage passes 90 %: leave the running workers going, commit, rewrite RESUME HERE (what is
   running, what waits for review), and stop. Nothing is merged without your review.
