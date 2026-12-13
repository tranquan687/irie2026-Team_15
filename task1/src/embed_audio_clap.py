"""Embed every corpus clip with a HF CLAP model, window by window.

Each clip is decoded at 48 kHz mono and cut into 10 s windows (hop 10 s; the last
partial window is kept if >= 1 s, a clip shorter than 10 s is one window).
Clips longer than MAX_WINDOWS windows are covered by MAX_WINDOWS evenly spaced windows.

Output: cache/<model_tag>/audio_windows.npz with
    emb      float16 [N_windows, D]  (L2-normalised)
    clip_idx int32   [N_windows]     index into sound_ids
    sound_ids        [N_clips]

    python src/embed_audio_clap.py --model laion/larger_clap_general
"""
import argparse
import csv
from pathlib import Path

import librosa
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import ClapModel, ClapProcessor

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "irie2026-rwsbench"
SR, WIN, MAX_WINDOWS = 48000, 10.0, 60


class Clips(Dataset):
    def __init__(self, sound_ids):
        self.ids = sound_ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        y, _ = librosa.load(DATA / "audio" / f"{self.ids[i]}.mp3", sr=SR, mono=True)
        w = int(WIN * SR)
        if len(y) <= w:
            return i, [y]
        starts = list(range(0, len(y) - int(SR), w))  # windows with >= 1 s of audio
        if len(starts) > MAX_WINDOWS:
            starts = [starts[k] for k in np.linspace(0, len(starts) - 1, MAX_WINDOWS).round().astype(int)]
        return i, [y[s:s + w] for s in starts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="laion/larger_clap_general")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()

    tag = a.model.split("/")[-1]
    out = ROOT / "cache" / tag / "audio_windows.npz"
    out.parent.mkdir(parents=True, exist_ok=True)

    sound_ids = [r["sound_id"] for r in csv.DictReader(open(DATA / "corpus.csv"))]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = ClapModel.from_pretrained(a.model).to(dev).eval()
    proc = ClapProcessor.from_pretrained(a.model)

    loader = DataLoader(Clips(sound_ids), batch_size=None, num_workers=12, prefetch_factor=4)
    embs, clip_idx = [], []
    for n, (i, windows) in enumerate(loader):
        for b in range(0, len(windows), a.batch):
            chunk = [np.asarray(x, dtype=np.float32) for x in windows[b:b + a.batch]]
            feats = proc(audio=chunk, sampling_rate=SR, return_tensors="pt")
            feats = {k: v.to(dev) for k, v in feats.items()}
            with torch.no_grad():
                e = model.get_audio_features(**feats).pooler_output
            e = torch.nn.functional.normalize(e.float(), dim=-1)
            embs.append(e.cpu().numpy().astype(np.float16))
            clip_idx += [i] * len(chunk)
        if n % 200 == 0:
            print(f"{n}/{len(sound_ids)} clips, {len(clip_idx)} windows", flush=True)

    np.savez(out, emb=np.concatenate(embs), clip_idx=np.array(clip_idx, dtype=np.int32),
             sound_ids=np.array(sound_ids))
    print("saved", out, len(clip_idx), "windows")


if __name__ == "__main__":
    main()
