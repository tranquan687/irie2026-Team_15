#!/bin/bash
# Evaluate each task as soon as its features exist. run_eval.py stops by itself if the baseline is off by > 0.01.
cd "$(dirname "$0")/../.." && source research/exp34/env.sh; L=$B/logs
say(){ echo "$(date '+%F %T') $*"; }
ev(){ say "START eval $1"; flock -o -x /data/gpu.lock $IRIE_PY research/exp34/run_eval.py --task $1 > $L/eval_$1.log 2>&1; say "EVAL $1 rc=$?"; }
v= a=
while [ -z "$v$a" ] || [ -z "$v" ] || [ -z "$a" ]; do
  [ -z "$v" ] && grep -q 'OUTPUT OK vembed' $L/features.log && { ev video; v=1; }
  [ -z "$a" ] && grep -q 'OUTPUT OK adense' $L/resume_audio.log && { ev audio; a=1; }
  [ -z "$v" ] && grep -qE 'FAILED (vcaption|vembed)' $L/features.log && { say "FAILED video features"; v=1; }
  [ -z "$a" ] && grep -q FAILED $L/resume_audio.log && { say "FAILED audio features"; a=1; }
  sleep 10
done
say EVAL_DONE
