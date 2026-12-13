"""Step 4: LLM query expansion (HyDE-style) with Qwen3-8B via vLLM.

For every train/dev/test query, writes a hypothetical description of the video in the same layout as
the VLM captions, resolving indirect references (metaphors, nicknames, riddles) into concrete terms.
Output: features/qexp_<tag>.json  {query_id: expansion}
Run with .venv_vllm:  .venv_vllm/bin/python src/expand_query.py
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FEAT, load_queries  # noqa: E402

PROMPT = """Someone is searching a collection of short vertical videos (YouTube Shorts / TikTok style) for one video they remember. Their description:
"{q}"

The description may be vague, use metaphors or nicknames, describe the viewer's own situation instead of the video, or refer to things indirectly (for example "the boot-shaped country" means Italy; "like a canary in a coal mine, but for drinking water" means animals used to monitor water quality). First work out concretely what the video shows, then write how a video indexer would describe that video, using these sections:

Format: the kind of video and its visual style.
People and things: the main people, characters, animals and objects.
Setting: where it takes place.
What happens: the events in order.
On-screen text: text that is likely to appear on screen.
Topic: what the video is about, including the names of the concepts, games, characters, places or phenomena involved.
Keywords: 10-15 search keywords and synonyms.

Keep every detail from the description, make indirect references explicit, and do not add details that contradict it. About 200 words."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--tag", default="qwen3_8b")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    qs = [q for s in ["train", "dev", "test"] for q in load_queries(s)]
    llm = LLM(model=args.model, max_model_len=4096, gpu_memory_utilization=0.85, max_num_seqs=64)
    sp = SamplingParams(temperature=0.0, max_tokens=600, repetition_penalty=1.05)
    convs = [[{"role": "user", "content": PROMPT.format(q=q["query"])}] for q in qs]
    outs = llm.chat(convs, sp, chat_template_kwargs={"enable_thinking": False})
    res = {q["query_id"]: o.outputs[0].text.strip() for q, o in zip(qs, outs)}
    p = os.path.join(FEAT, f"qexp_{args.tag}.json")
    json.dump(res, open(p, "w"), ensure_ascii=False, indent=1)
    print("wrote", p, len(res))


if __name__ == "__main__":
    main()
