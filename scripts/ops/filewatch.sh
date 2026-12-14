#!/bin/bash
# STRICT RULE (30-min progress check) for jobs without a PID of their own (e.g. subagents): every 60 s checks that each
# FILE still grows; exits 3 (STALL) when one has not grown for 30 min, exits 0 when every FILE contains its done marker
# or MAXH hours have passed (MARKER "-" = no marker). Follows symlinks. Usage: filewatch.sh MAXH MARKER FILE [FILE...]
MAXH=$1; MARK=$2; shift 2; start=$(date +%s)
declare -A last since
for f in "$@"; do last[$f]=$(stat -L -c %s "$f" 2>/dev/null || echo 0); since[$f]=$start; done
while :; do
  sleep 60; now=$(date +%s); done_all=1
  for f in "$@"; do
    s=$(stat -L -c %s "$f" 2>/dev/null || echo 0)
    [ "$s" != "${last[$f]}" ] && { last[$f]=$s; since[$f]=$now; }
    [ "$MARK" = "-" ] && done_all=0 || grep -q "$MARK" "$f" 2>/dev/null || done_all=0
    if [ $(( now - ${since[$f]} )) -ge 1800 ] ; then
      echo "STALL: $f unchanged 30 min $(date -Is)"; exit 3; fi
  done
  [ $done_all = 1 ] && { echo "DONE $(date -Is)"; exit 0; }
  [ $(( now - start )) -ge $(( MAXH * 3600 )) ] && { echo "MAXH reached $(date -Is)"; exit 0; }
done
