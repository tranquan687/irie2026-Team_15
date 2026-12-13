#!/bin/bash
# Waits until the GPU has >20 GB free twice in a row (2 min apart), then runs one rerank job.
cd "$(dirname "$0")"
wait_gpu() {
  while true; do
    f1=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "$f1" -gt 20000 ]; then
      sleep 120
      f2=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
      [ "$f2" -gt 20000 ] && return
    fi
    sleep 60
  done
}
wait_gpu; echo "$(date) GPU free -> dev"
.venv_vllm/bin/python src/rerank_vlm.py --splits dev --k 20 > logs/rerank_dev.log 2>&1
rc=$?; echo "$(date) dev exit $rc"
[ $rc -eq 0 ] || exit $rc
wait_gpu; echo "$(date) GPU free -> train,test"
.venv_vllm/bin/python src/rerank_vlm.py --splits train,test --k 20 > logs/rerank_train_test.log 2>&1
rc=$?; echo "$(date) train,test exit $rc"; exit $rc
