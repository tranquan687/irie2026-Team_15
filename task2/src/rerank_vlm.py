"""Step 3: pointwise VLM reranking of first-stage candidates.

For each (query, candidate video) pair the VLM watches the video (plus its ASR transcript) and is asked
whether it is the described video; the score is logit P(Yes) - logit P(No) of the first answer token.
The video + transcript come first in the prompt so vLLM's prefix cache is reused across queries.

Reads features/cands_<split>.json, appends to features/rerank/<tag>_<split>.jsonl (resumable).
Run with .venv_vllm:  .venv_vllm/bin/python src/rerank_vlm.py --split dev --k 20
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FEAT, ROOT, asr_text  # noqa: E402

VID_DIR = os.path.join(ROOT, "data", "videos", "videos")

CONTEXT = "Automatic speech transcript of this video (may contain errors):\n\"\"\"{t}\"\"\"\n\n"
QUESTION = (
    "Someone is trying to find a short video they remember. Their description:\n\"{q}\"\n\n"
    "Is this video the one they are describing? The key details (people, objects, actions, events, "
    "spoken or written content) must match. Answer with only Yes or No."
)
# v2: detail-checking variant used for the second-pass prompt ensemble
QUESTION_V2 = (
    "A viewer remembers a short video and describes it like this:\n\"{q}\"\n\n"
    "Check every specific detail of this description against the video you just watched: who appears and "
    "what they look like or wear, the objects, what happens and in which order, how it ends, and what is "
    "said or written on screen. Several similar videos exist, so a video that matches the general topic "
    "but gets a specific detail wrong is not the one. Does this video match all the details? "
    "Answer with only Yes or No."
)
QUESTIONS = {"v1": QUESTION, "v2": QUESTION_V2}


def transcript_block(vid):
    en, orig = asr_text(vid)
    t = en or orig
    if not t:
        return "This video has no detectable speech.\n\n"
    return CONTEXT.format(t=t[:1200] + (" ..." if len(t) > 1200 else ""))


def yes_no_logit(lp):
    py = pn = 0.0
    for v in lp.values():
        w = (v.decoded_token or "").strip().lower()
        if w == "yes":
            py += math.exp(v.logprob)
        elif w == "no":
            pn += math.exp(v.logprob)
    return math.log(py + 1e-9) - math.log(pn + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct-FP8")
    ap.add_argument("--splits", default="dev")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--num-frames", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--tag", default="qwen3vl8b")
    ap.add_argument("--prompt", default="v1", choices=sorted(QUESTIONS))
    ap.add_argument("--cands", default="cands", help="candidate file prefix in features/")
    ap.add_argument("--max-model-len", type=int, default=8192)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    jobs = []  # (split, qid, query, vid)
    os.makedirs(os.path.join(FEAT, "rerank"), exist_ok=True)
    for split in args.splits.split(","):
        out_p = os.path.join(FEAT, "rerank", f"{args.tag}_{split}.jsonl")
        done = set()
        if os.path.exists(out_p):
            done = {(r["query_id"], r["video_id"]) for r in map(json.loads, open(out_p))}
        for q in json.load(open(os.path.join(FEAT, f"{args.cands}_{split}.json"))):
            for v in q["cands"][: args.k]:
                if (q["query_id"], v) not in done:
                    jobs.append((split, q["query_id"], q["query"], v))
    jobs.sort(key=lambda j: j[3])  # group by video for prefix-cache hits
    print(f"{len(jobs)} pairs to score", flush=True)
    if not jobs:
        return

    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.85,
        max_num_batched_tokens=args.max_model_len,
        limit_mm_per_prompt={"video": 1, "image": 0},
        allowed_local_media_path=VID_DIR,
        media_io_kwargs={"video": {"num_frames": args.num_frames}},
        mm_processor_kwargs={"max_pixels": args.num_frames * 360 * 640, "num_frames": args.num_frames},
        max_num_seqs=8,
        enable_prefix_caching=True,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)

    t0 = time.time()
    for c in range(0, len(jobs), args.chunk):
        batch = jobs[c : c + args.chunk]
        convs = [
            [{"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": "file://" + os.path.join(VID_DIR, v + ".mp4")}},
                {"type": "text", "text": transcript_block(v) + QUESTIONS[args.prompt].format(q=query)},
            ]}]
            for _, _, query, v in batch
        ]
        outs = llm.chat(convs, sp, use_tqdm=False)
        files = {}
        for (split, qid, _, v), o in zip(batch, outs):
            s = yes_no_logit(o.outputs[0].logprobs[0])
            f = files.setdefault(split, open(os.path.join(FEAT, "rerank", f"{args.tag}_{split}.jsonl"), "a"))
            f.write(json.dumps({"query_id": qid, "video_id": v, "score": round(s, 4)}) + "\n")
        for f in files.values():
            f.close()
        n = c + len(batch)
        el = time.time() - t0
        print(f"{n}/{len(jobs)}  {el / 60:.1f} min  eta {el / n * (len(jobs) - n) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
