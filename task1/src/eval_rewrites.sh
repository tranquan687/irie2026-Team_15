#!/usr/bin/env bash
# Score one rewrite file with all 7 first-stage sources and evaluate the ensemble.
#   bash src/eval_rewrites.sh Qwen3-8B-fewshot
# (cache/rewrites_<TAG>.jsonl must exist; few-shot example queries are excluded from the evaluation)
set -euo pipefail
TAG=$1
cd "$(dirname "$0")/.."
RW=cache/rewrites_$TAG.jsonl
PY=~/miniconda3/envs/irie/bin/python
for m in laion/larger_clap_general laion/larger_clap_music_and_speech laion/clap-htsat-unfused laion/clap-htsat-fused; do
  $PY src/cache_scores.py --model $m --rewrites $RW 2>&1 | grep -E "saved|Error" || true
done
PYTHONPATH=src ~/miniconda3/envs/msclap/bin/python src/msclap_scores.py --rewrites $RW 2>&1 | grep -E "saved|Error" || true
$PY src/text_scores.py --which bm25 dense --rewrites $RW 2>&1 | grep -E "saved|Error" || true
$PY src/ensemble.py --rewrites $TAG --exclude train_012 train_022 train_026 train_032 \
  --models msclap2023 larger_clap_general clap-htsat-unfused clap-htsat-fused larger_clap_music_and_speech dense_Qwen3-Embedding-4B bm25 \
  2>&1 | grep -v -i warn
