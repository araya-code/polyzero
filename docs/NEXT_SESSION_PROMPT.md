# Next session prompt (written 14 Dec 2026 ~21:30 IST, for a fresh Claude session on this Linux PC)

Paste this into the new session (working directory /home/arjun/polyzero-m2):

---
Continue PolyZero M2 on this Linux PC (native Linux, Ryzen 9 5950X 16 cores, RX 9060 XT). I'm Arjun, the owner, a
student. You are the senior partner: decide like a senior engineer, push back with reasons, explain simply, keep
messages short. This is a long-term project ("a legacy, not a task"): the best untextured flat-colour low-poly 3D maker,
running on any PC, CPU included.

**Read first, in order:**
1. docs/HANDOFF.md, the section "RESUME HERE (14 Dec ~21:30)".
2. docs/DECISIONS.md D47, D50 (+ amendments 1, 2 and "D50 result"), D51, **D52, D53**.
3. docs/m2/stop_c/design_study_leaf.md, then docs/m2/stop_c/advisor_d52_review.md (the required changes you must follow).
4. docs/M2_PLAN_DRAFT.md (actions_v1, Task List steps 5–8, M2 gate).

**Working rules (all still in force):**
- Work autonomously until I say stop, and never leave the PC idle. If I don't answer a decision within 30 minutes, take
  the best decision, record it, and keep going.
- Use the **advisor** agent at real decision points, **always with effort "xhigh"** (never max).
- **D53 rules R1–R14** are binding. The most important: never lower a bar to pass; pre-register before measuring; every
  speed change is exact with the old path kept; the exact verifier (kernel + judge) is always the final check; data =
  what is built.
- Git: commit with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Use wip/* branches only. No force-push.
  Never handle my credentials. Push only when I ask.
- Wait for a background job by PID (`while kill -0 PID; do sleep 30; done`), never with `pgrep -f` (a hook blocks it).
  Track every detached job with a background watcher. Heartbeat every 30 min on long runs, and do real work meanwhile.
- **STRICT RULE — progress check every 30 min (Arjun, 15 Dec, after 3.5 h lost to a ROCm deadlock):** every
  background job is checked at least every 30 min for PROGRESS (its log grows / its output advances), not only that
  its PID is alive. Launch every long job with `scripts/ops/watchdog.sh LOG PID...` as its background watcher (it exits
  with STALL when the log has not grown for 30 min). On a stall: inspect at once (threads, wchan, log), kill and fix.
  CPU jobs and pytest always run with `CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=` and a `timeout`.
- Timing runs run alone (load < 1), with no pytest or other PolyZero jobs during them. At most 2 CPU-4 jobs at once.
- **H2 isolation (D45 R7):** never open targets/h2 files and never read the raw rows/log of an H2 run. Only
  scripts/h2_aggregates.py output and counts. I run H2 scripts myself.
- Python: /home/arjun/polyzero/.venv/bin/python. Env for runs: `PYTHONHASHSEED=0`; CPU timing with
  `CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=` and `OMP_NUM_THREADS=4`.
- Rust (for D52 O2): installed by rustup into ~/.cargo (minimal profile, PATH not modified). Use
  `~/.cargo/bin/cargo` or `export PATH=$HOME/.cargo/bin:$PATH`. If ~/.cargo/bin/rustc is missing, the install did not
  finish: ask me before installing again.

**What to do next (D52 order):**
1. O1 measurement first: clamps and no-ops per kind on the 5,400 pilot programs (out/gen_pilot/rows.jsonl; regenerate
   with polyzero.gen.generate) + the 45 + the 7.
2. O1 normal form (review change 1, cases a–d) + tests, then the w_max threshold (checks-only/closed form from
   ops.inset_prep / ops.bevel_prep, bisection fallback counted), the decoder mask (conservative: a bin is legal only if
   its largest decodable width <= w_max), and the exhaustive mask probe test. Record the actions_v1 amendment.
3. O2 prototype (2 working days): Rust/pyo3 hot path for _cross/newell/face loops of extrude/loopcut/inset/bevel + raster,
   **and** a pure-Python scalar control arm. Keep Rust only if it beats the control by >= 2x. Use the two-tier
   equivalence rule (review 9(iv)) against scripts/kernel_fingerprint.py --check docs/m2/stop_c/kernel_fp_ref.json.
4. The pre-registered STOP C re-measure (D52 outcome table), alone, before step 8.
5. Step 6 (all kinds + dataset v0, NF applied) continues on the critical path. Train nano5/10/15 at step 7.
---
