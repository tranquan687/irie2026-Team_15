#!/bin/bash
# Usage: ./gpu_wait.sh CMD [ARGS...]
# Waits until the GPU has >20 GB free twice in a row (2 min apart), then runs CMD.
cd "$(dirname "$0")"
while true; do
  f1=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$f1" -gt 20000 ]; then
    sleep 120
    f2=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$f2" -gt 20000 ] && break
  fi
  sleep 60
done
echo "$(date) GPU free -> $*"
"$@"
rc=$?; echo "$(date) exit $rc"; exit $rc
