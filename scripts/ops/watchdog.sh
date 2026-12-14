#!/bin/bash
# STRICT RULE (Arjun, 15 Dec): every background job is checked every 30 min for PROGRESS, not only "is the PID alive".
# Usage: watchdog.sh LOG PID [PID...]   Exits 0 when every PID has ended; exits 3 (STALL) when LOG has not grown for
# 30 min while a PID is still alive, so the session is woken to investigate (e.g. the 15 Dec ROCm deadlock: 3.5 h lost).
LOG=$1; shift
last=$(stat -c %s "$LOG" 2>/dev/null || echo 0); since=$(date +%s)
while :; do
  alive=0; for p in "$@"; do kill -0 "$p" 2>/dev/null && alive=1; done
  [ $alive = 0 ] && { echo "DONE $(date -Is)"; exit 0; }
  sleep 60
  now=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
  if [ "$now" != "$last" ]; then last=$now; since=$(date +%s); fi
  if [ $(( $(date +%s) - since )) -ge 1800 ]; then
    echo "STALL: $LOG unchanged 30 min, pids $* alive $(date -Is)"; exit 3
  fi
done
