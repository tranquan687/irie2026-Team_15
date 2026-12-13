"""AudioSet tagging (527 classes) of every corpus clip with AST.

16 kHz mono, 10 s windows (AST's training length), hop 10 s, at most MAX_WINDOWS
evenly spaced windows per clip. Per clip we keep the max and the mean over windows
of the sigmoid probabilities.

Output: cache/audioset_tags_ast.npz with
    prob_max, prob_mean  float32 [n_clips, 527]
    labels               [527]
    sound_ids            [n_clips]

    python src/tag_audioset.py
"""
import csv
from pathlib import Path

import librosa
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import ASTFeatureExtractor, ASTForAudioClassification

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "irie2026-rwsbench"
MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
SR, WIN, MAX_WINDOWS = 16000, 10, 60


class Clips(Dataset):
    def __init__(self, ids):
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        y, _ = librosa.load(DATA / "audio" / f"{self.ids[i]}.mp3", sr=SR, mono=True)
        w = WIN * SR
        if len(y) <= w:
            return i, [y]
        starts = list(range(0, len(y) - SR, w))
        if len(starts) > MAX_WINDOWS:
            starts = [starts[k] for k in np.linspace(0, len(starts) - 1, MAX_WINDOWS).round().astype(int)]
        return i, [y[s:s + w] for s in starts]


def main():
    sids = [r["sound_id"] for r in csv.DictReader(open(DATA / "corpus.csv"))]
    fe = ASTFeatureExtractor.from_pretrained(MODEL)
    model = ASTForAudioClassification.from_pretrained(MODEL).cuda().eval().half()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]

    pmax = np.zeros((len(sids), len(labels)), np.float32)
    pmean = np.zeros_like(pmax)
    loader = DataLoader(Clips(sids), batch_size=None, num_workers=12, prefetch_factor=4)
    for n, (i, wins) in enumerate(loader):
        probs = []
        for b in range(0, len(wins), 32):
            x = fe([np.asarray(w, np.float32) for w in wins[b:b + 32]], sampling_rate=SR, return_tensors="pt")
            with torch.no_grad():
                logits = model(input_values=x["input_values"].cuda().half()).logits
            probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        p = np.concatenate(probs)
        pmax[i], pmean[i] = p.max(0), p.mean(0)
        if n % 500 == 0:
            print(f"{n}/{len(sids)}", flush=True)

    out = ROOT / "cache" / "audioset_tags_ast.npz"
    np.savez(out, prob_max=pmax, prob_mean=pmean, labels=np.array(labels), sound_ids=np.array(sids))
    print("saved", out)
    for k in range(3):
        top = np.argsort(-pmax[k])[:5]
        print(sids[k], [(labels[j], round(float(pmax[k, j]), 2)) for j in top])


if __name__ == "__main__":
    main()
