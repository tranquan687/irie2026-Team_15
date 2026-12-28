#!/bin/bash
# Evaluate each task whose features exist. A task with missing features is reported and skipped, and the exit
# status is then 1. run_eval.py stops by itself if the baseline is off by > 0.01.
cd "$(dirname "$0")/../.." && source research/exp34/env.sh || exit 1
L=$B/logs; mkdir -p "$L" || exit 1
say(){ echo "$(date '+%F %T') $*"; }
bad=0
need(){ [ -s "$1" ] || { say "MISSING $1"; ok=0; }; }
need_json(){ local n; n=$(ls "$1" 2>/dev/null | grep -c '\.json$'); [ "$n" -ge 3193 ] || { say "MISSING $1: $n of 3193 .json files"; ok=0; }; }
ev(){
  [ $ok = 1 ] || { say "SKIP eval $1: build the missing files first (research/exp34/build_features.sh)"; bad=1; return; }
  say "START eval $1"; flock -o -x "$GPU_LOCK" "$IRIE_PY" research/exp34/run_eval.py --task $1 > "$L/eval_$1.log" 2>&1; local rc=$?
  say "EVAL $1 rc=$rc"; [ $rc = 0 ] || { say "see $L/eval_$1.log"; bad=1; }
}
ok=1
for f in data/video_ids.txt data/queries/train.jsonl data/queries/dev.jsonl \
         features/emb/full_Qwen3-Embedding-4B.npy features/emb/caption_Qwen3-Embedding-4B.npy; do need task2/$f; done
need_json task2/features/asr; need_json task2/features/caption
ev video
ok=1
for m in msclap2023 larger_clap_general clap-htsat-unfused clap-htsat-fused larger_clap_music_and_speech; do
  need task1/cache/$m/audio_windows.npz; done
for f in cache/dense_Qwen3-Embedding-4B/doc_segments.npz cache/captions_Qwen2-Audio-7B-Instruct.jsonl \
         cache/audioset_tags_ast.npz irie2026-rwsbench/corpus.csv irie2026-rwsbench/train/qrels.csv; do need task1/$f; done
[ -x "$MSCLAP_PY" ] || { say "MISSING MS-CLAP Python: $MSCLAP_PY (set MSCLAP_PY)"; ok=0; }
ev audio
say EVAL_DONE
exit $bad
