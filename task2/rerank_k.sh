#!/bin/bash
# Usage: ./rerank_k.sh K   -> waits for a free GPU, then reranks top-K for dev, train and test (resumable).
cd "$(dirname "$0")"
K=${1:-40}
while true; do
  f1=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$f1" -gt 20000 ]; then
    sleep 120
    f2=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    [ "$f2" -gt 20000 ] && break
  fi
  sleep 60
done
echo "$(date) GPU free -> rerank k=$K"
.venv_vllm/bin/python src/rerank_vlm.py --splits dev,train,test --k "$K" > logs/rerank_k$K.log 2>&1
rc=$?; echo "$(date) exit $rc"; exit $rc
