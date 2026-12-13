#!/bin/bash
# Runs every efficiency benchmark stage in its own environment (results/efficiency.json).
cd "$(dirname "$0")"
source env.sh
python src/benchmark_efficiency.py --stage asr > logs/bench_asr.log 2>&1 || exit 1
python src/benchmark_efficiency.py --stage embed > logs/bench_embed.log 2>&1 || exit 2
.venv_vllm/bin/python src/benchmark_efficiency.py --stage caption > logs/bench_caption.log 2>&1 || exit 3
.venv_vllm/bin/python src/benchmark_efficiency.py --stage rerank32 > logs/bench_rerank32.log 2>&1 || exit 4
.venv_vllm/bin/python src/benchmark_efficiency.py --stage rerank64 > logs/bench_rerank64.log 2>&1 || exit 5
