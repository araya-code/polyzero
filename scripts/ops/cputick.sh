#!/bin/bash
# Progress signal for jobs that print nothing for long stretches: every 5 min append the total CPU ticks of the PIDs
# and ALL their descendants to LOG, ONLY when they grew (a deadlocked / sleeping tree adds nothing, so watchdog.sh on
# LOG still reports a STALL). Usage: cputick.sh LOG PID...   (exits when every PID has ended)
LOG=$1; shift; last=-1
tree() { local p=$1; echo $p; for c in $(ps -o pid= --ppid $p); do tree $c; done; }
while :; do
  alive=0; t=0
  for p in "$@"; do
    [ -r /proc/$p/stat ] || continue
    alive=1
    for q in $(tree $p); do
      [ -r /proc/$q/stat ] && t=$(( t + $(awk '{print $14 + $15}' /proc/$q/stat 2>/dev/null || echo 0) ))
    done
  done
  [ $alive = 0 ] && exit 0
  [ "$t" != "$last" ] && { echo "$(date -Is) cpu_ticks $t" >> "$LOG"; last=$t; }
  sleep 300
done
