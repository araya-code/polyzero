---
name: rocm-hide-gpu-for-tests
description: Run pytest and CPU jobs with the GPU hidden; two concurrent ROCm processes deadlocked for 3.5 h (15 Dec)
metadata:
  node_type: memory
  type: feedback
  originSessionId: a6e97b41-b692-4a5c-966b-3c7c9555fc6e
  modified: 2026-12-14T19:53:16.463Z
---

Always launch pytest and CPU-only PolyZero jobs with `CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=`, and wrap them in `timeout`.

**Why:** On 14–15 Dec, two pytest runs launched in parallel without the GPU hidden both initialised ROCm (RX 9060 XT, hipblaslt). They hung in `kfd_wait_on_events` at ~24 % for 3.5 hours overnight. That wasted the Linux box ([[linux-time-is-scarce]]).

**How to apply:**
- Every background job: GPU hidden unless it really needs the GPU. Add `timeout`.
- STRICT RULE (Arjun, 15 Dec): check every background job every 30 min for PROGRESS. Use
  /home/arjun/polyzero-m2/scripts/ops/watchdog.sh LOG PID... as the background watcher; it exits STALL after 30 min with
  no log growth. Also written in docs/HANDOFF.md and docs/NEXT_SESSION_PROMPT.md.
