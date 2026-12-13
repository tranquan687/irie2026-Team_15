"""MS-CLAP 2023 (microsoft/msclap): window embeddings + cached score matrices.

Run in the separate `msclap` conda env (msclap needs transformers<5, numpy<2):
    ~/miniconda3/envs/msclap/bin/python src/msclap_scores.py

Audio: 44.1 kHz mono, 7 s windows (the model's training length), hop 7 s, at most
MAX_WINDOWS evenly spaced windows per clip; a clip shorter than 7 s is repeated to 7 s,
as msclap itself does. Text longer than the 77-token limit is cut so that the GPT-2
end-of-text token the encoder relies on is kept.

Writes cache/msclap2023/audio_windows.npz and cache/msclap2023/scores_<rewrites>.npz.
"""
import argparse
import csv
from pathlib import Path

import librosa
import numpy as np
import torch
from msclap import CLAP
from torch.utils.data import DataLoader, Dataset

from cache_scores import DEFAULT_RW, save_qemb, save_scores

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "irie2026-rwsbench"
TAG, SR, WIN, MAX_WINDOWS = "msclap2023", 44100, 7, 80


class Clips(Dataset):
    def __init__(self, ids):
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        y, _ = librosa.load(DATA / "audio" / f"{self.ids[i]}.mp3", sr=SR, mono=True)
        w = WIN * SR
        if len(y) <= w:
            return i, [np.tile(y, int(np.ceil(w / max(len(y), 1))))[:w]]
        starts = list(range(0, len(y) - SR, w))
        if len(starts) > MAX_WINDOWS:
            starts = [starts[k] for k in np.linspace(0, len(starts) - 1, MAX_WINDOWS).round().astype(int)]
        out = []
        for s in starts:
            seg = y[s:s + w]
            if len(seg) < w:  # last partial window: repeat to full length
                seg = np.tile(seg, int(np.ceil(w / len(seg))))[:w]
            out.append(seg)
        return i, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rewrites", default=str(DEFAULT_RW))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--qemb", action="store_true", help="only save query embeddings")
    a = ap.parse_args()

    clap = CLAP(version="2023", use_cuda=True)
    clap.clap.eval()
    cache = ROOT / "cache" / TAG / "audio_windows.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    sids = [r["sound_id"] for r in csv.DictReader(open(DATA / "corpus.csv"))]

    if not cache.exists():
        embs, cidx = [], []
        loader = DataLoader(Clips(sids), batch_size=None, num_workers=12, prefetch_factor=4)
        for n, (i, wins) in enumerate(loader):
            for b in range(0, len(wins), a.batch):
                x = torch.tensor(np.stack(wins[b:b + a.batch]), dtype=torch.float32).cuda()
                with torch.no_grad():
                    e = clap.clap.audio_encoder(x)[0]
                embs.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy().astype(np.float16))
                cidx += [i] * len(wins[b:b + a.batch])
            if n % 200 == 0:
                print(f"{n}/{len(sids)} clips, {len(cidx)} windows", flush=True)
        np.savez(cache, emb=np.concatenate(embs), clip_idx=np.array(cidx, dtype=np.int32), sound_ids=np.array(sids))
        print("saved", cache, len(cidx), "windows")
    z = np.load(cache)

    tok = clap.tokenizer

    def fit(t, limit=clap.args.text_len - 3):
        ids = tok.encode(t)
        return t if len(ids) <= limit else tok.decode(ids[:limit])

    def embed_fn(texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            e = clap.get_text_embeddings([fit(t) for t in texts[i:i + bs]])
            out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)

    if a.qemb:
        return save_qemb(TAG, a.rewrites, embed_fn)
    save_scores(TAG, a.rewrites, embed_fn, z["emb"].astype(np.float32), z["clip_idx"], list(z["sound_ids"]))


if __name__ == "__main__":
    main()
