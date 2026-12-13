"""Caption every corpus clip with Audio Flamingo 3 (nvidia/audio-flamingo-3-hf).

Same segments as src/caption_audio.py (whole clip up to 30 s, else up to 3 evenly spread
30 s segments), so the two caption sets line up segment by segment.

Note: do not pass padding=True to apply_chat_template -- it also reaches the audio feature
extractor and breaks the 30 s feature length (the model then describes the wrong sound).

Output: cache/captions_audio-flamingo-3-hf.jsonl ({"sound_id", "seg", "start_s", "caption"}),
resumable.
    python src/caption_af3.py
"""
import argparse
import csv
import json

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor

from caption_audio import DATA, ROOT, SR, Segments, plan

MODEL = "nvidia/audio-flamingo-3-hf"
# No example adjectives: with "(e.g. loud, distant, metallic, rhythmic, echoing)" (the Qwen2-Audio
# prompt) AF3 copies them and describes about half of all clips as a passing train.
PROMPT = ("Describe what can be heard in this audio clip in one or two sentences. Name the sound sources and "
          "what they are doing, and describe the sound and the environment.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    out = ROOT / "cache" / f"captions_{MODEL.split('/')[-1]}.jsonl"
    done = {(o["sound_id"], o["seg"]) for o in map(json.loads, open(out))} if out.exists() else set()
    durations = {r["sound_id"]: float(r["duration_s"]) for r in csv.DictReader(open(DATA / "corpus.csv"))}
    items = [it for it in plan(durations) if (it[0], it[1]) not in done]
    print(f"{len(done)} segments done, {len(items)} to go", flush=True)

    proc = AutoProcessor.from_pretrained(MODEL)
    proc.tokenizer.padding_side = "left"
    model = AudioFlamingo3ForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    loader = DataLoader(Segments(items), batch_size=a.batch, num_workers=8, prefetch_factor=2,
                        collate_fn=lambda b: list(zip(*b)))
    n = 0
    with open(out, "a") as f:
        for sids, segs, starts, audios in loader:
            audios = [y if len(y) >= SR // 2 else np.pad(y, (0, SR // 2 - len(y))) for y in audios]
            convs = [[{"role": "user", "content": [{"type": "text", "text": PROMPT}, {"type": "audio", "audio": y}]}]
                     for y in audios]
            enc = proc.apply_chat_template(convs, tokenize=True, add_generation_prompt=True, return_dict=True).to("cuda")
            enc["input_features"] = enc["input_features"].to(torch.bfloat16)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=100, do_sample=False)
            caps = proc.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for sid, seg, st, c in zip(sids, segs, starts, caps):
                f.write(json.dumps({"sound_id": sid, "seg": seg, "start_s": st, "caption": c.strip()}) + "\n")
            f.flush()
            n += len(sids)
            if n % (a.batch * 25) == 0 or n == len(items):
                print(f"{n}/{len(items)}  e.g. {sids[0]}: {caps[0].strip()[:120]}", flush=True)


if __name__ == "__main__":
    main()
