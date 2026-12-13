"""Step 1a: ASR for every video with faster-whisper large-v3.

For each video writes features/asr/<video_id>.json with:
  language, language_prob, duration,
  segments: [{start, end, text, no_speech_prob, avg_logprob}]   (original language)
  translation: [{start, end, text}]                              (English, only if language != en)
Resumable: videos whose JSON already exists are skipped.

Usage: python src/asr.py [--limit N] [--shard i/n]
"""
import argparse
import json
import os
import sys
import time

from faster_whisper import BatchedInferencePipeline, WhisperModel, decode_audio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VID_DIR = os.path.join(ROOT, "data", "videos", "videos")
OUT_DIR = os.path.join(ROOT, "features", "asr")


def run(pipe, audio, task, language=None):
    segs, info = pipe.transcribe(
        audio,
        task=task,
        language=language,
        batch_size=16,
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    out = [
        {
            "start": round(s.start, 2),
            "end": round(s.end, 2),
            "text": s.text.strip(),
            "no_speech_prob": round(s.no_speech_prob, 3),
            "avg_logprob": round(s.avg_logprob, 3),
        }
        for s in segs
    ]
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--model", default="large-v3")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    ids = [l.strip() for l in open(os.path.join(ROOT, "data", "video_ids.txt")) if l.strip()]
    i, n = map(int, args.shard.split("/"))
    ids = ids[i::n]
    todo = [v for v in ids if not os.path.exists(os.path.join(OUT_DIR, v + ".json"))]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} videos to process", flush=True)

    model = WhisperModel(args.model, device="cuda", compute_type="float16")
    pipe = BatchedInferencePipeline(model=model)

    t0 = time.time()
    for k, vid in enumerate(todo):
        path = os.path.join(VID_DIR, vid + ".mp4")
        try:
            audio = decode_audio(path, sampling_rate=16000)
            rec = {"video_id": vid, "duration": round(len(audio) / 16000, 2)}
            segs, info = run(pipe, audio, "transcribe")
            rec["language"] = info.language
            rec["language_prob"] = round(info.language_probability, 3)
            rec["segments"] = segs
            rec["translation"] = []
            if segs and info.language != "en":
                tr, _ = run(pipe, audio, "translate", language=info.language)
                rec["translation"] = [{k2: s[k2] for k2 in ("start", "end", "text")} for s in tr]
        except Exception as e:  # keep going on broken files
            print(f"[ERR] {vid}: {e!r}", file=sys.stderr, flush=True)
            continue  # no file written, so a rerun retries it
        tmp = os.path.join(OUT_DIR, vid + ".json.tmp")
        with open(tmp, "w") as f:
            json.dump(rec, f, ensure_ascii=False)
        os.replace(tmp, os.path.join(OUT_DIR, vid + ".json"))
        if (k + 1) % 25 == 0 or k == len(todo) - 1:
            el = time.time() - t0
            print(f"{k + 1}/{len(todo)}  {el / 60:.1f} min  eta {el / (k + 1) * (len(todo) - k - 1) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
