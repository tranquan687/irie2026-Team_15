#!/bin/bash
# Captions + dense embeddings for the audio corpus. On a 24 GB RTX 3090 that also drives the desktop,
# caption_audio.py ran out of memory from allocator fragmentation at the default batch of 8;
# expandable segments avoid that without changing the batch. Resumable.
cd "$(dirname "$0")/../../task1" && source ../research/exp34/env.sh || exit 1
say(){ echo "$(date '+%F %T') $*"; }
[ -s cache/dense_Qwen3-Embedding-4B/doc_segments.npz ] && { say "SKIP: the audio embeddings already exist"; exit 0; }
for f in irie2026-rwsbench/corpus.csv irie2026-rwsbench/audio; do
  [ -e $f ] || { say "ERROR: missing task1/$f (see the data layout in README.md)"; exit 1; }; done
L=$B/logs; mkdir -p "$L" cache || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for i in 1 2 3; do say START acaption try $i
  flock -o -x "$GPU_LOCK" "$IRIE_PY" src/caption_audio.py > "$L/feat_acaption_r$i.log" 2>&1 && { touch "$L/acaption.ok"; break; }; done
[ -e "$L/acaption.ok" ] || { say "FAILED acaption, see $L/feat_acaption_r*.log"; exit 1; }
say OUTPUT OK acaption; mkdir -p cache/dense_Qwen3-Embedding-4B; say START adense
flock -o -x "$GPU_LOCK" "$IRIE_PY" src/dense_qemb.py > "$L/feat_adense.log" 2>&1   # ends with an error after saving: no rewrite file
[ -s cache/dense_Qwen3-Embedding-4B/doc_segments.npz ] && say OUTPUT OK adense || { say "FAILED adense, see $L/feat_adense.log"; exit 1; }
