"""Rewrite noisy forum requests into short audio captions with a local LLM.

For every train + test query, the LLM returns JSON:
    {"captions": [3-5 short AudioCaps-style sentences describing what is heard],
     "tags": [sound-event keywords]}

Output: cache/rewrites_<model_tag>.jsonl (one object per query; re-running skips
queries already present, so an interrupted run resumes).

    python src/rewrite_queries.py --model Qwen/Qwen3-8B
"""
import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "irie2026-rwsbench"

SYSTEM = """You turn requests for sound effects into search queries for an audio search engine.
The engine matches short captions that describe what a recording SOUNDS like (like the AudioCaps / Clotho datasets).

Given a forum post in which someone asks for a sound, write JSON with:
- "captions": 3 to 5 different captions, each one sentence of 5-20 words, in the style "A dog barks repeatedly while cars pass by in the distance".
  Describe the audible sound itself: its source, action, texture, rhythm, pitch, loudness, distance, environment.
  If the post asks for several different sounds, give each main sound its own caption.
  If the post is vague or uses onomatopoeia, guess the most likely real sound.
  Ignore greetings, links, deadlines, file formats, licences and what the sound will be used for, unless it changes how it sounds.
- "tags": 3 to 10 short sound-event keywords (e.g. "door creak", "footsteps", "rain").
Return only the JSON object."""

EXAMPLE_USER = """Title: need sound for my game
Post: hi all, i'm making a little horror game and i need the sound of someone walking slowly up old wooden stairs, the steps should creak. also maybe a door opening slowly at the top? link plz, mp3 or wav is fine. thanks!!"""

EXAMPLE_ASSISTANT = """{"captions": ["Slow footsteps climb wooden stairs that creak under each step", "Old wooden floorboards creak as a person walks slowly indoors", "A wooden door slowly creaks open on squeaky hinges", "Creaking footsteps on a staircase in a quiet house"], "tags": ["footsteps", "stairs", "wood creak", "door creak", "squeaky hinge", "indoor"]}"""


def load_queries():
    qs = []
    for split in ["train", "test"]:
        qs += [json.loads(l) for l in open(DATA / split / "queries.jsonl")]
    return qs


def user_msg(q):
    body = " ".join(q["query"].split())
    if len(body) > 3000:
        body = body[:3000] + " ..."
    return f"Title: {q['title'].strip()}\nPost: {body}"


def parse(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    try:
        obj = json.loads(m.group(0))
        caps = [str(c).strip() for c in obj.get("captions", []) if str(c).strip()]
        tags = [str(t).strip() for t in obj.get("tags", []) if str(t).strip()]
        return caps, tags, bool(caps)
    except Exception:
        return [], [], False


FEWSHOT_QIDS = ["train_012", "train_022", "train_026", "train_032"]


# Answers written by hand from the captions of the clips judged relevant to these train
# requests: they show the expected style and that close alternatives also count.
FEWSHOT_ANSWERS = {
    "train_012": {"captions": ["Heavy rain drums on a metal tin roof with a steady rhythmic patter",
                               "Water droplets drip onto a hard surface with an echo during a rainstorm",
                               "Continuous heavy rainfall heard from a porch outdoors",
                               "Rain water runs and splashes steadily"],
                  "tags": ["rain", "rain on surface", "raindrop", "tin roof", "dripping water", "water"]},
    "train_022": {"captions": ["A magical shimmering whoosh with a rising electronic chirp as a cartoon character teleports",
                               "A quick electronic sine-wave sweep that speeds up into a warble",
                               "A short bell-like chime chord rings out and fades",
                               "A swirling sci-fi transition sound effect"],
                  "tags": ["sound effect", "whoosh", "magic", "chime", "electronic tone", "cartoon", "transition"]},
    "train_026": {"captions": ["An eerie high-pitched tone slowly rises and falls in pitch like a theremin",
                               "A bowed metal saw sings with a wavering, ghostly whine",
                               "A high ringing metallic tone with scraping, like a violin bow on metal",
                               "A spooky whistling sound gliding up and down"],
                  "tags": ["theremin", "singing saw", "eerie", "whine", "high-pitched", "glide"]},
    "train_032": {"captions": ["Soft crackling and popping vinyl record noise with a steady hiss",
                               "Old radio static with faint crackles",
                               "A record player hisses and crackles in the background",
                               "Random small pops and clicks over low static noise"],
                  "tags": ["vinyl crackle", "static", "hiss", "pops", "record player", "noise"]},
}
FEWSHOT_NOTE = ("\nClips that are close alternatives (a similar source or a similar sound) also satisfy a "
                "request, so after the exact sound, cover the most likely close alternatives.")


def fewshot_examples():
    qs = {q["query_id"]: q for q in load_queries()}
    return [(user_msg(qs[q]), json.dumps(FEWSHOT_ANSWERS[q])) for q in FEWSHOT_QIDS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--fewshot", action="store_true", help="real train examples (see FEWSHOT_QIDS)")
    ap.add_argument("--think", action="store_true", help="Qwen3 thinking mode")
    ap.add_argument("--samples", type=int, default=1, help=">1: sample this many rewrites and merge them")
    ap.add_argument("--tag", default="", help="suffix of the output file name")
    a = ap.parse_args()

    name = a.model.split("/")[-1] + (f"-{a.tag}" if a.tag else "")
    out = ROOT / "cache" / f"rewrites_{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["query_id"] for l in open(out)} if out.exists() else set()
    todo = [q for q in load_queries() if q["query_id"] not in done]
    print(f"{len(done)} done, {len(todo)} to go -> {out.name}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    shots = fewshot_examples() if a.fewshot else [(EXAMPLE_USER, EXAMPLE_ASSISTANT)]
    if a.fewshot:
        print("few-shot example answer:", shots[0][1][:300], flush=True)

    def prompt(q):
        msgs = [{"role": "system", "content": SYSTEM + (FEWSHOT_NOTE if a.fewshot else "")}]
        for u, r in shots:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": r}]
        msgs.append({"role": "user", "content": user_msg(q)})
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=a.think)

    gen_kw = dict(max_new_tokens=1500 if a.think else 400)
    if a.samples > 1:
        gen_kw.update(do_sample=True, temperature=0.8, top_p=0.95, num_return_sequences=a.samples)
    elif a.think:
        gen_kw.update(do_sample=True, temperature=0.6, top_p=0.95)  # Qwen3's advice for thinking mode
    else:
        gen_kw.update(do_sample=False)

    torch.manual_seed(0)
    todo.sort(key=lambda q: len(q["query"]))  # similar lengths per batch -> less padding
    n_fail = 0
    with open(out, "a") as f:
        for i in range(0, len(todo), a.batch):
            batch = todo[i:i + a.batch]
            enc = tok([prompt(q) for q in batch], return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, **gen_kw)
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for b, q in enumerate(batch):
                caps, tags, raws, ok = [], [], [], False
                for t in texts[b * a.samples:(b + 1) * a.samples]:
                    c, g, k = parse(t)
                    ok |= k
                    caps += [x for x in c if x.lower() not in {y.lower() for y in caps}]
                    tags += [x for x in g if x.lower() not in {y.lower() for y in tags}]
                    raws.append(t)
                n_fail += not ok
                f.write(json.dumps({"query_id": q["query_id"], "captions": caps, "tags": tags,
                                    "ok": ok, "raw": raws if a.samples > 1 else raws[0]}) + "\n")
            f.flush()
            print(f"{i + len(batch)}/{len(todo)}  parse failures so far: {n_fail}", flush=True)


if __name__ == "__main__":
    main()
