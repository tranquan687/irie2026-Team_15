"""Step 2: dense video description with a VLM (Qwen3-VL via vLLM).

For each video writes features/caption/<video_id>.json: {video_id, model, num_frames, caption}.
The (cleaned, English) ASR transcript is given as context, but the prompt asks for what is *shown*.
Resumable. Run with the .venv_vllm interpreter:
  .venv_vllm/bin/python src/caption.py [--ids-file f] [--limit N] [--out-dir features/caption]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FEAT, ROOT, asr_text, load_ids  # noqa: E402

VID_DIR = os.path.join(ROOT, "data", "videos", "videos")

PROMPT = """You are indexing short videos so that people can later find them from a vague description of what they remember.
Watch the video and write a detailed, factual description in English with these sections:

Format: the kind of video (e.g. gameplay clip, tutorial, countryball animation, dashcam footage, cooking video, VTuber stream clip, prank, vlog, science explainer, sports highlight, meme, animation) and its visual style.
People and things: the main people, characters, animals and important objects, with distinguishing details (appearance, clothing and colours, hair, approximate age, species, brand or game names if visible).
Setting: where it takes place.
What happens: the events in chronological order, including the key action, any surprise, joke or twist, and how it ends.
On-screen text: all readable titles, captions and labels, translated into English if needed (keep proper names).
Topic: one or two sentences on what the video is about or what it teaches or shows.

Describe only what can be seen or heard; do not invent details. Be specific but concise (about 350 words in total); never repeat an item and do not write long exhaustive lists.{transcript}"""


def build_prompt(vid):
    en, orig = asr_text(vid)
    t = en or orig
    if not t:
        return PROMPT.format(transcript="\n\nThe video has no detectable speech.")
    if len(t) > 1500:
        t = t[:1500] + " ..."
    return PROMPT.format(transcript=f"\n\nAutomatic speech transcript (may contain errors), for context only:\n\"\"\"{t}\"\"\"")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct-FP8")
    ap.add_argument("--ids-file", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--num-frames", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--out-dir", default=os.path.join(FEAT, "caption"))
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    os.makedirs(args.out_dir, exist_ok=True)
    ids = [l.strip() for l in open(args.ids_file)] if args.ids_file else load_ids()
    todo = [v for v in ids if not os.path.exists(os.path.join(args.out_dir, v + ".json"))]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} videos to caption", flush=True)

    llm = LLM(
        model=args.model,
        max_model_len=12288,
        gpu_memory_utilization=0.90,
        limit_mm_per_prompt={"video": 1, "image": 0},
        allowed_local_media_path=VID_DIR,
        media_io_kwargs={"video": {"num_frames": args.num_frames}},
        mm_processor_kwargs={"max_pixels": args.num_frames * 360 * 640, "num_frames": args.num_frames},
        max_num_seqs=16,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, repetition_penalty=1.05,
                        frequency_penalty=0.3)

    t0 = time.time()
    for c in range(0, len(todo), args.chunk):
        batch = todo[c : c + args.chunk]
        convs = [
            [{"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": "file://" + os.path.join(VID_DIR, v + ".mp4")}},
                {"type": "text", "text": build_prompt(v)},
            ]}]
            for v in batch
        ]
        try:
            outs = llm.chat(convs, sp, use_tqdm=False)
        except Exception as e:  # fall back to one-by-one so a bad file does not kill the chunk
            print(f"[chunk error] {e!r}; retrying individually", file=sys.stderr, flush=True)
            outs = []
            for v, cv in zip(batch, convs):
                try:
                    outs.append(llm.chat([cv], sp, use_tqdm=False)[0])
                except Exception as e2:
                    print(f"[ERR] {v}: {e2!r}", file=sys.stderr, flush=True)
                    outs.append(None)
        for v, o in zip(batch, outs):
            if o is None:
                continue
            rec = {"video_id": v, "model": args.model, "num_frames": args.num_frames,
                   "caption": o.outputs[0].text.strip(), "finish": o.outputs[0].finish_reason,
                   "prompt_tokens": len(o.prompt_token_ids)}
            with open(os.path.join(args.out_dir, v + ".json"), "w") as f:
                json.dump(rec, f, ensure_ascii=False)
        done = c + len(batch)
        el = time.time() - t0
        print(f"{done}/{len(todo)}  {el / 60:.1f} min  eta {el / done * (len(todo) - done) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
