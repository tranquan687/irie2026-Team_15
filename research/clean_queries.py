"""Query cleaning (Research Exploration, step 0): one fixed Qwen3-8B prompt per task removes
context that does not identify the target, and keeps the details that do.

    audio : forum post (title + body) -> 1-3 declarative sentences describing the requested sound
    video : remembered-video description -> the same description without conversational filler

Decoding is greedy with thinking disabled, so the output is deterministic for a given prompt.
Only labelled queries are cleaned (audio: 279 train; video: 106 train + 60 dev).

Output: research/queries/<task>_clean.jsonl with
    {"query_id", "original", "clean", "raw_output"}

    python research/clean_queries.py --task audio
    python research/clean_queries.py --task video
"""
import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

IRIE = Path(__file__).resolve().parent.parent
OUT = IRIE / "research" / "queries"

# ------------------------------------------------------------------ prompts (fixed)
AUDIO_SYSTEM = """You clean requests for a sound-effect search engine.
Given a forum post (title and body) in which someone asks for a sound, rewrite it as a short, clean description of the requested sound that keeps only the information that identifies that sound.

Rules:
- Keep every detail that describes the requested sound: its source, the action, how many times it happens, its texture, pitch, loudness, duration, distance, environment, and comparisons such as "like a ...". If the post asks for several sounds, keep all of them.
- Remove everything else: greetings, thanks, self-introductions, what the sound will be used for (film, game, school project), deadlines, file formats, licences, links and requests for help.
- Keep the poster's own key words. Do not add details that are not in the post, do not guess, and do not explain.
- If the post names a film, song or game as a reference, keep the poster's description of how it sounds; keep the name only when the post gives no other description.
- Write declarative sentences that describe the sound, like "A rusty gate squeaks twice as it opens." Use at most 3 sentences and at most 40 words.
Return only the clean description."""

AUDIO_SHOTS = [
    ("Title: gate sound\nPost: Hi! I'm making a class presentation. I need a rusty gate squeaking twice as it opens. Thanks in advance!",
     "A rusty gate squeaks twice as it opens."),
    ("Title: need sound for my game\nPost: hi all, i'm making a little horror game and i need the sound of someone walking slowly up "
     "old wooden stairs, the steps should creak. also maybe a door opening slowly at the top? link plz, mp3 or wav is fine. thanks!!",
     "Someone walks slowly up old wooden stairs and the steps creak. A door slowly opens at the top."),
    ("Title: Sound from that old cartoon\nPost: Does anyone know the sound when a cartoon character runs away really fast? Kind of a "
     "rising whistle followed by a pop, like in the old Saturday morning cartoons. I need it for a YouTube intro by Friday, "
     "royalty free please.",
     "A cartoon character runs away really fast: a rising whistle followed by a pop."),
]

# v2 (audio): same length limit, stricter faithfulness, and a medium-length example so that
# detailed posts keep their distinguishing details instead of being cut to one short sentence.
AUDIO_SYSTEM_V2 = """You clean requests for a sound-effect search engine.
Given a forum post (title and body) in which someone asks for a sound, rewrite it as a short, clean description of the requested sound that keeps only the information that identifies that sound.

Rules:
- Keep every detail that describes the requested sound: its source, the action, how many times it happens, its texture, pitch, loudness, duration, distance, environment, and comparisons such as "like a ...". If the post asks for several sounds, keep all of them.
- Keep every detail that distinguishes this sound from similar sounds (number, speed, material, setting), even if the description gets longer. A detailed post gets a longer description than a short post.
- If the post says what the sound should NOT be like, keep that.
- Use only words and facts from the post, and keep the poster's own key words. Never add a sound, a source or a property that the post does not mention. Do not guess and do not explain.
- Remove everything else: greetings, thanks, self-introductions, what the sound will be used for (film, game, school project), deadlines, file formats, licences, links and requests for help.
- If the post names a film, song or game as a reference, keep the poster's description of how it sounds; keep the name only when the post gives no other description.
- Write declarative sentences that describe the sound, like "A rusty gate squeaks twice as it opens." Use at most 3 sentences and at most 40 words.
Return only the clean description."""

AUDIO_SHOTS_V2 = AUDIO_SHOTS + [
    ("Title: Old train at a station\nPost: Hey everyone! For our school radio drama I'm looking for an old steam train pulling "
     "out of a small station. It should start slow, with a few loud hisses of steam and the chugging getting faster, a whistle "
     "blowing twice, and some people talking on the platform in the background. No modern electric trains please, mp3 if possible. Cheers!",
     "An old steam train pulls out of a small station. It starts slow with loud hisses of steam, the chugging gets faster, "
     "a whistle blows twice, and people talk on the platform. Not a modern electric train."),
]

# v3 (audio): v2 plus (a) never describe the post or the user, (b) a post that only names a sound
# keeps that name and gets no explanation; two short examples for terse posts; and a post-check
# that replaces any output still describing the request with the v1 output (flagged).
AUDIO_SYSTEM_V3 = AUDIO_SYSTEM_V2.replace(
    "Return only the clean description.",
    """- Always describe the sound itself. Never describe the post, the request, the poster or the user (no "The user is looking for", no "The request is unclear").
- If the post gives few details, describe the named sounds with the post's own words, in one short sentence per sound. If it only names a sound, keep that name and do not explain what the word means.
Return only the clean description.""")

AUDIO_SHOTS_V3 = AUDIO_SHOTS_V2 + [
    ("Title: dog and car crash\nPost: need dog bark and car crash. pls help",
     "A dog barks. A car crashes."),
    ("Title: hiccup sound??\nPost: anyone have hiccups? thx",
     "Someone hiccups."),
]
META = re.compile(r"\b(request(s|ed)?|the post|poster|the user|user is|unclear|no sound)\b|^\[", re.I)

VIDEO_SYSTEM = """You clean descriptions that people write when they search for a short video they remember.
Rewrite the description so that it keeps only the information that identifies the video.

Rules:
- Remove conversational filler and memory talk: "I remember", "I saw a video where", "the one where", "I think", "basically", "after watching it, I learned that", requests for help and greetings.
- Keep every detail about what is shown, said or written in the video: people, animals, objects, actions, places, on-screen text, quotes, the topic and the format.
- Keep the person's own words and their order as far as possible. Do not add details, do not resolve indirect references (keep "the boot-shaped country" as it is), and do not explain.
- If the description is already clean, return it unchanged.
Return only the clean description."""

VIDEO_SHOTS = [
    ("I remember the one where a dog steals a sandwich off the counter while the owner is filming, I think it was a golden retriever.",
     "A dog, a golden retriever, steals a sandwich off the counter while the owner is filming."),
    ("A guy explains a math trick on a whiteboard in under a minute.",
     "A guy explains a math trick on a whiteboard in under a minute."),
    ("Basically I saw a video where a cat knocks a cup of coffee over the woman at the desk, please help me find it.",
     "A cat knocks a cup of coffee over the woman at the desk."),
]


# ------------------------------------------------------------------ data
def load_audio():
    d = IRIE / "task1" / "irie2026-rwsbench" / "train" / "queries.jsonl"
    out = []
    for q in map(json.loads, open(d)):
        body = " ".join(q["query"].split())
        if len(body) > 3000:
            body = body[:3000] + " ..."
        # "original" is the text the retriever sees for the unmodified request (title + body)
        out.append({"query_id": q["query_id"], "original": f"{q['title'].strip()}. {body}",
                    "prompt": f"Title: {q['title'].strip()}\nPost: {body}"})
    return out


def load_video():
    out = []
    for split in ["train", "dev"]:
        for q in map(json.loads, open(IRIE / "task2" / "data" / "queries" / f"{split}.jsonl")):
            out.append({"query_id": q["query_id"], "original": q["query"], "prompt": q["query"]})
    return out


def postprocess(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^(clean description|description)\s*:\s*", "", text, flags=re.I)
    text = " ".join(text.split())
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["audio", "video"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--version", choices=["v1", "v2", "v3"], default="v1", help="v2/v3: revised audio prompts")
    a = ap.parse_args()

    qs = load_audio() if a.task == "audio" else load_video()
    if a.task == "audio":
        system, shots = {"v1": (AUDIO_SYSTEM, AUDIO_SHOTS), "v2": (AUDIO_SYSTEM_V2, AUDIO_SHOTS_V2),
                         "v3": (AUDIO_SYSTEM_V3, AUDIO_SHOTS_V3)}[a.version]
    else:
        assert a.version == "v1", "only the audio prompt has a v2"
        system, shots = VIDEO_SYSTEM, VIDEO_SHOTS
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / (f"{a.task}_clean.jsonl" if a.version == "v1" else f"{a.task}_clean_{a.version}.jsonl")

    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()

    def prompt(q):
        msgs = [{"role": "system", "content": system}]
        for u, r in shots:
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": r}]
        msgs.append({"role": "user", "content": q["prompt"]})
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    order = sorted(range(len(qs)), key=lambda i: len(qs[i]["prompt"]))
    res = {}
    for s in range(0, len(order), a.batch):
        idx = order[s:s + a.batch]
        enc = tok([prompt(qs[i]) for i in idx], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=160, do_sample=False, temperature=None, top_p=None, top_k=None)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, t in zip(idx, texts):
            res[i] = (t, postprocess(t))
        print(f"{s + len(idx)}/{len(qs)}", flush=True)

    v1 = {}
    if a.version == "v3":  # post-check: outputs that still describe the request fall back to v1
        v1 = {o["query_id"]: o["clean"] for o in map(json.loads, open(OUT / f"{a.task}_clean.jsonl"))}
    n_fb = 0
    with open(out, "w") as f:
        for i, q in enumerate(qs):
            raw, clean = res[i]
            rec = {"query_id": q["query_id"], "original": q["original"], "clean": clean or q["original"], "raw_output": raw}
            if v1 and META.search(rec["clean"]):  # fall back to v1, or to the original if v1 fails too
                fb = "v1" if not META.search(v1[q["query_id"]]) else "original"
                rec.update(clean=v1[q["query_id"]] if fb == "v1" else q["original"], fallback=fb, rejected=rec["clean"])
                n_fb += 1
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("wrote", out, f"({n_fb} outputs replaced by v1 after the post-check)" if v1 else "")


if __name__ == "__main__":
    main()
