#!/bin/bash
# Rebuild the corpus features that retrievers.py needs. Resumable: a step whose output exists is skipped,
# and each step waits only for its own environment, model and data (state files in /data/IRIE_finalproject/logs).
# Two light lanes run side by side (audio encoders | Whisper); the two large models then run alone.
# Light jobs share /data/gpu.lock, heavy jobs hold it exclusively.
#   nohup setsid bash research/exp34/build_features.sh > /data/IRIE_finalproject/logs/features.log 2>&1 &
cd "$(dirname "$0")/../.." && REPO=$PWD
B=/data/IRIE_finalproject; L=$B/logs; T1=$REPO/task1; T2=$REPO/task2
say(){ echo "$(date '+%F %T') $*"; }
envok(){ until grep -q "^ENV_OK $1" $L/setup_$1.log 2>/dev/null; do grep -qE '^(INSTALL|CUDA)_FAIL' $L/setup_$1.log 2>/dev/null && return 1; sleep 5; done; }
nj(){ ls "$1" 2>/dev/null | grep -c '\.json$'; }
step(){ # name env lockmode dir output-test command...
  local n=$1 e=$2 lk=$3 dir=$4 out=$5 t rc; shift 5
  eval "$out" && { say "SKIP $n"; return 0; }
  envok $e || { say "FAILED $n: env $e"; return 1; }
  for t in 1 2; do
    say "START $n"; local s=$SECONDS
    (cd $dir && source $REPO/research/exp34/env.sh && flock -o $lk /data/gpu.lock "$@") > $L/feat_$n.log 2>&1; rc=$?
    say "END $n rc=$rc $((SECONDS-s))s"
    eval "$out" && { say "OUTPUT OK $n"; return 0; }
  done
  say "FAILED $n: output missing"; return 1
}
I=$B/envs/irie/bin/python; M=$B/envs/msclap/bin/python; V=$B/envs/vllm/bin/python
mkdir -p $T1/cache/dense_Qwen3-Embedding-4B
audio_lane(){
  for m in larger_clap_general clap-htsat-unfused clap-htsat-fused larger_clap_music_and_speech; do
    step clap_$m irie -s $T1 "[ -s $T1/cache/$m/audio_windows.npz ]" $I src/embed_audio_clap.py --model laion/$m; done
  step tags irie -s $T1 "[ -s $T1/cache/audioset_tags_ast.npz ]" $I src/tag_audioset.py
  # exits with an error after saving the windows, because the query rewrites are not here (same for adense)
  step msclap msclap -s $T1 "[ -s $T1/cache/msclap2023/audio_windows.npz ]" env PYTHONPATH=src $M src/msclap_scores.py
}
audio_lane & A=$!
step asr irie -s $T2 "[ \$(nj $T2/features/asr) -ge 3193 ]" $I src/asr.py & W=$!
wait $A $W
step acaption irie -x $T1 "[ -e $L/acaption.ok ]" bash -c "$I src/caption_audio.py && touch $L/acaption.ok" &&
step adense irie -x $T1 "[ -s $T1/cache/dense_Qwen3-Embedding-4B/doc_segments.npz ]" $I src/dense_qemb.py
[ $(nj $T2/features/asr) -ge 3193 ] &&
step vcaption vllm -x $T2 "[ \$(nj $T2/features/caption) -ge 3193 ]" $V ${VCAPTION:-src/caption.py} &&
step vembed irie -x $T2 "[ -s $T2/features/emb/full_Qwen3-Embedding-4B.npy ] && [ -s $T2/features/emb/caption_Qwen3-Embedding-4B.npy ]" $I src/retrieve.py
say ALL_STEPS_FINISHED
