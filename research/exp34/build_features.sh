#!/bin/bash
# Rebuild the corpus features that retrievers.py needs. Resumable: a step whose output exists is skipped.
# Missing data or a missing environment stops the script, or that step, with a message; it never waits for them.
# Two light lanes run side by side (audio encoders | Whisper); the two large models then run alone.
# Light jobs share $GPU_LOCK, heavy jobs hold it exclusively. Paths come from env.sh; logs go to $IRIE_BASE/logs.
# The exit status is 1 if any step failed.
#   nohup setsid bash research/exp34/build_features.sh > /tmp/features.log 2>&1 &
cd "$(dirname "$0")/../.." && REPO=$PWD && source research/exp34/env.sh || exit 1
L=$B/logs; T1=$REPO/task1; T2=$REPO/task2
say(){ echo "$(date '+%F %T') $*"; }
nj(){ ls "$1" 2>/dev/null | grep -c '\.json$'; }
step(){ # name python lockmode dir output-test command...
  local n=$1 e=$2 lk=$3 dir=$4 out=$5 t rc; shift 5
  eval "$out" && { say "SKIP $n"; return 0; }
  [ -x "$e" ] || { say "FAILED $n: Python not found: $e (set IRIE_BASE, IRIE_PY, MSCLAP_PY or VLLM_PY)"; return 1; }
  for t in 1 2; do
    say "START $n"; local s=$SECONDS
    (cd "$dir" && flock -o $lk "$GPU_LOCK" "$@") > "$L/feat_$n.log" 2>&1; rc=$?
    say "END $n rc=$rc $((SECONDS-s))s"
    eval "$out" && { say "OUTPUT OK $n"; return 0; }
  done
  say "FAILED $n: output missing, see $L/feat_$n.log"; return 1
}
I=$IRIE_PY; M=$MSCLAP_PY; V=$VLLM_PY
for f in task1/irie2026-rwsbench/corpus.csv task1/irie2026-rwsbench/audio task2/data/video_ids.txt task2/data/videos/videos; do
  [ -e $f ] || { say "ERROR: missing $f (see the data layout in README.md)"; exit 1; }; done
mkdir -p "$L" $T1/cache/dense_Qwen3-Embedding-4B
audio_lane(){
  local bad=0
  for m in larger_clap_general clap-htsat-unfused clap-htsat-fused larger_clap_music_and_speech; do
    step clap_$m $I -s $T1 "[ -s $T1/cache/$m/audio_windows.npz ]" $I src/embed_audio_clap.py --model laion/$m || bad=1; done
  step tags $I -s $T1 "[ -s $T1/cache/audioset_tags_ast.npz ]" $I src/tag_audioset.py || bad=1
  # exits with an error after saving the windows, because the query rewrites are not here (same for adense)
  step msclap $M -s $T1 "[ -s $T1/cache/msclap2023/audio_windows.npz ]" env PYTHONPATH=src $M src/msclap_scores.py || bad=1
  return $bad
}
audio_lane & A=$!
step asr $I -s $T2 "[ \$(nj $T2/features/asr) -ge 3193 ]" $I src/asr.py & W=$!
bad=0; wait $A || bad=1; wait $W || bad=1
step acaption $I -x $T1 "[ -e $L/acaption.ok ]" bash -c "$I src/caption_audio.py && touch $L/acaption.ok" &&
step adense $I -x $T1 "[ -s $T1/cache/dense_Qwen3-Embedding-4B/doc_segments.npz ]" $I src/dense_qemb.py || bad=1
[ $(nj $T2/features/asr) -ge 3193 ] &&
step vcaption $V -x $T2 "[ \$(nj $T2/features/caption) -ge 3193 ]" $V ${VCAPTION:-src/caption.py} &&
step vembed $I -x $T2 "[ -s $T2/features/emb/full_Qwen3-Embedding-4B.npy ] && [ -s $T2/features/emb/caption_Qwen3-Embedding-4B.npy ]" $I src/retrieve.py || bad=1
say "ALL_STEPS_FINISHED failed=$bad"
exit $bad
