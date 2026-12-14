#!/bin/bash
# Progress signal for jobs that print nothing until they end: every 5 min append the PIDs' total CPU ticks to LOG,
# ONLY when they grew (a deadlocked / sleeping process adds nothing, so watchdog.sh on LOG still reports a STALL).
# Usage: cputick.sh LOG PID...   (exits when every PID has ended)
LOG=$1; shift; last=-1
while :; do
  alive=0; t=0
  for p in "$@"; do
    [ -r /proc/$p/stat ] || continue
    alive=1
    for q in $p $(ps -o pid= --ppid $p) ; do  # the job and its children (timeout -> python)
      [ -r /proc/$q/stat ] && t=$(( t + $(awk '{print $14 + $15}' /proc/$q/stat) ))
    done
  done
  [ $alive = 0 ] && exit 0
  [ "$t" != "$last" ] && { echo "$(date -Is) cpu_ticks $t" >> "$LOG"; last=$t; }
  sleep 300
done
