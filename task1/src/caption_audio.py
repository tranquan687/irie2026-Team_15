"""Caption every corpus clip with a local audio-language model (Qwen2-Audio-7B-Instruct).

16 kHz mono. A clip up to SEG seconds is captioned whole; a longer clip is captioned
on up to MAX_SEGS segments of SEG seconds spread evenly over it (start ... end), so a
long recording's different parts are described.

Output: cache/captions_<model_tag>.jsonl, one line per segment:
    {"sound_id", "seg", "start_s", "caption"}
Re-running skips segments already present (resumable).

    python src/caption_audio.py
"""
import argparse
import csv
import json
from pathlib import Path

import librosa
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "irie2026-rwsbench"
SR, SEG, MAX_SEGS = 16000, 30, 3
PROMPT = ("Describe what can be heard in this audio clip in one or two sentences. "
          "Name the sound sources and what they are doing, and describe the sound "
          "(e.g. loud, distant, metallic, rhythmic, echoing) and the environment.")


class Segments(Dataset):
    """Flat list of (sound_id, seg, start) items; loads only the needed audio."""

    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        sid, seg, start = self.items[k]
        y, _ = librosa.load(DATA / "audio" / f"{sid}.mp3", sr=SR, mono=True, offset=start, duration=SEG)
        return sid, seg, start, y


def plan(durations):
    items = []
    for sid, d in durations.items():
        if d <= SEG:
            items.append((sid, 0, 0.0))
        else:
            starts = np.linspace(0, d - SEG, min(MAX_SEGS, int(np.ceil(d / SEG))))
            items += [(sid, j, round(float(s), 2)) for j, s in enumerate(starts)]
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2-Audio-7B-Instruct")
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    out = ROOT / "cache" / f"captions_{a.model.split('/')[-1]}.jsonl"
    done = set()
    if out.exists():
        done = {(o["sound_id"], o["seg"]) for o in map(json.loads, open(out))}
    durations = {r["sound_id"]: float(r["duration_s"]) for r in csv.DictReader(open(DATA / "corpus.csv"))}
    items = [it for it in plan(durations) if (it[0], it[1]) not in done]
    print(f"{len(done)} segments done, {len(items)} to go", flush=True)

    proc = AutoProcessor.from_pretrained(a.model)
    proc.tokenizer.padding_side = "left"
    model = Qwen2AudioForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    conv = [{"role": "user", "content": [{"type": "audio", "audio_url": "clip"}, {"type": "text", "text": PROMPT}]}]
    text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)

    loader = DataLoader(Segments(items), batch_size=a.batch, num_workers=8, prefetch_factor=2,
                        collate_fn=lambda b: list(zip(*b)))
    n = 0
    with open(out, "a") as f:
        for sids, segs, starts, audios in loader:
            audios = [y if len(y) >= SR // 2 else np.pad(y, (0, SR // 2 - len(y))) for y in audios]
            enc = proc(text=[text] * len(audios), audio=list(audios), sampling_rate=SR,
                       return_tensors="pt", padding=True).to("cuda")
            enc["input_features"] = enc["input_features"].to(torch.bfloat16)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=80, do_sample=False)
            caps = proc.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for sid, seg, st, c in zip(sids, segs, starts, caps):
                f.write(json.dumps({"sound_id": sid, "seg": seg, "start_s": st, "caption": c.strip()}) + "\n")
            f.flush()
            n += len(sids)
            if n % (a.batch * 20) == 0 or n == len(items):
                print(f"{n}/{len(items)}  e.g. {sids[0]}: {caps[0].strip()[:120]}", flush=True)


if __name__ == "__main__":
    main()
