#!/bin/bash
# Second-pass reranking of the top-5: (A) 64 frames, prompt v1; (B) 32 frames, prompt v2.
cd "$(dirname "$0")"
.venv_vllm/bin/python src/rerank_vlm.py --cands top5 --k 5 --splits dev,train,test \
  --num-frames 64 --max-model-len 12288 --tag f64 > logs/rerank_f64.log 2>&1 || exit 1
.venv_vllm/bin/python src/rerank_vlm.py --cands top5 --k 5 --splits dev,train,test \
  --prompt v2 --tag p2 > logs/rerank_p2.log 2>&1 || exit 2
